// 이 파일은 오디오 callback thread와 DSP/GTCRN worker thread 사이에서
// 고정 크기 float audio block을 전달하는 lock-free SPSC queue를 정의한다.
//
// SPSC는 Single Producer / Single Consumer의 약자이며 다음 사용만 허용한다.
//
//   Producer thread 한 개  -> tryPush()
//   Consumer thread 한 개  -> tryPop()
//
// Queue는 생성 후 메모리를 추가로 할당하지 않고, mutex나 조건 변수를
// 사용하지 않으며, full/empty 상태에서는 기다리지 않고 즉시 false를
// 반환한다. 따라서 오디오 callback처럼 block하면 안 되는 경로에서 사용할
// 수 있다.
//
// 주의사항:
// - 여러 producer 또는 여러 consumer가 동시에 접근하면 안 된다.
// - clear()는 producer와 consumer가 모두 정지한 상태에서만 호출해야 한다.
// - size()/empty()/full()은 실행 중 상태를 관찰하는 진단용 snapshot이다.
// - Thread를 깨우는 event와 overflow/underflow 통계는 queue 사용자가 관리한다.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace voice {

// BlockFrames:
//   한 audio block에 들어가는 mono float sample 수다. 현재 WASAPI 실험에서
//   128을 사용하면 한 block은 48 kHz 기준 약 2.6667 ms다.
//
// CapacityBlocks:
//   Queue가 동시에 보관할 수 있는 block 수다. read/write position을 별도로
//   관리하므로 ring buffer의 한 칸을 비워두지 않고 지정 용량 전체를 사용한다.
template <std::size_t BlockFrames, std::size_t CapacityBlocks>
class SpscAudioBlockQueue {
public:
    static_assert(BlockFrames > 0, "Audio block must contain samples");
    static_assert(CapacityBlocks > 0, "SPSC queue capacity must be positive");
    static_assert(
        BlockFrames <=
            std::numeric_limits<std::size_t>::max() / CapacityBlocks,
        "Audio block queue sample capacity overflows size_t");
    static_assert(
        CapacityBlocks <=
            std::numeric_limits<std::size_t>::max() / 2,
        "SPSC queue capacity is too large for wrap-safe position distance");

    // 실시간 callback에서 운영체제 mutex로 대체되는 atomic 연산을 피하기 위해
    // position에 사용하는 size_t atomic이 대상 플랫폼에서 항상 lock-free인지
    // compile time에 확인한다. 현재 목표인 Windows x64에서는 이 조건을 만족한다.
    static_assert(
        std::atomic<std::size_t>::is_always_lock_free,
        "SPSC queue position atomic must be lock-free");

    // Queue 내부와 호출자 코드에서 동일한 block 형식을 사용할 수 있도록
    // 고정 크기 std::array type을 공개한다.
    using AudioBlock = std::array<float, BlockFrames>;

    // Atomic position이 서로 같은 cache line을 반복해서 무효화하는 false
    // sharing을 줄이기 위한 보수적인 cache-line alignment 값이다.
    static constexpr std::size_t kCacheLineBytes = 64;

    // Template 인수를 외부 테스트 및 통계 코드에서 조회할 수 있는 상수다.
    static constexpr std::size_t kBlockFrames = BlockFrames;
    static constexpr std::size_t kCapacityBlocks = CapacityBlocks;
    static constexpr std::size_t kCapacitySamples =
        BlockFrames * CapacityBlocks;

    // 모든 block과 read/write position을 0으로 초기화한다. 생성자는 control
    // thread에서 실행해야 하며 처리 중 동적 메모리 할당은 발생하지 않는다.
    SpscAudioBlockQueue() noexcept {
        clear();
    }

    // Atomic position과 slot 소유권을 실수로 복제하지 않도록 복사와 이동을
    // 모두 금지한다. Queue는 async processor 객체 안에서 수명 전체를 유지한다.
    SpscAudioBlockQueue(const SpscAudioBlockQueue&) = delete;
    SpscAudioBlockQueue& operator=(const SpscAudioBlockQueue&) = delete;
    SpscAudioBlockQueue(SpscAudioBlockQueue&&) = delete;
    SpscAudioBlockQueue& operator=(SpscAudioBlockQueue&&) = delete;

    // Producer thread가 정확히 BlockFrames개의 sample을 queue 끝에 기록한다.
    //
    // 성공:
    //   빈 slot에 block을 복사하고 write position을 publish한 뒤 true를 반환한다.
    //
    // 실패:
    //   input이 nullptr이거나 queue가 full이면 상태를 변경하지 않고 false를
    //   반환한다. 기다리거나 기존의 아직 읽지 않은 block을 덮어쓰지 않는다.
    //
    // 이 함수는 단 하나의 producer thread에서만 호출해야 한다.
    bool tryPush(const float* input) noexcept {
        if (input == nullptr) {
            return false;
        }

        // writePosition은 producer만 수정하므로 relaxed load로 충분하다.
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_relaxed);

        // Consumer가 read position을 release-store한 뒤에야 해당 slot을 다시
        // 써야 한다. acquire load는 consumer의 읽기가 끝난 시점을 동기화한다.
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_acquire);

        // Unsigned position 차이는 counter가 overflow해도 modulo arithmetic으로
        // 동작한다. 차이가 용량이면 아직 읽지 않은 block이 모든 slot을 차지한
        // full 상태다.
        if (writePosition - readPosition >= CapacityBlocks) {
            return false;
        }

        // Monotonic position을 실제 원형 배열 index로 변환한다.
        const std::size_t slotIndex = writePosition % CapacityBlocks;
        std::copy_n(input, BlockFrames, blocks_[slotIndex].begin());

        // Slot 복사가 완전히 끝난 후 새 write position을 release-store한다.
        // Consumer의 acquire load가 이 값을 보면 block 내용도 함께 관찰한다.
        writePosition_.store(
            writePosition + 1, std::memory_order_release);
        return true;
    }

    // std::array 형태의 block을 producer queue에 기록하는 편의 overload다.
    // 실제 동기화와 full 검사는 pointer overload 한 곳에서 수행한다.
    bool tryPush(const AudioBlock& inputBlock) noexcept {
        return tryPush(inputBlock.data());
    }

    // Producer thread가 silence 한 block을 queue에 기록한다. Async output queue
    // 시작 시 safety block을 미리 넣을 때 사용한다. Full이면 false를 반환하며
    // 처리 중 메모리를 할당하지 않는다.
    bool tryPushSilence() noexcept {
        // write position과 read position의 의미 및 memory order는 일반
        // tryPush()와 같다. 임시 128-sample 배열을 stack에 만들지 않고 queue
        // slot을 직접 0으로 채운다.
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_relaxed);
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_acquire);
        if (writePosition - readPosition >= CapacityBlocks) {
            return false;
        }

        const std::size_t slotIndex = writePosition % CapacityBlocks;
        blocks_[slotIndex].fill(0.0F);
        writePosition_.store(
            writePosition + 1, std::memory_order_release);
        return true;
    }

    // Consumer thread가 가장 오래된 audio block을 output에 복사하여 제거한다.
    //
    // 성공:
    //   한 block을 복사하고 read position을 publish한 뒤 true를 반환한다.
    //
    // 실패:
    //   output이 nullptr이거나 queue가 empty이면 상태를 변경하지 않고 false를
    //   반환한다. 출력 buffer를 자동으로 0으로 만들지 않으므로, audio callback
    //   사용자는 실패 시 명시적으로 silence를 기록하고 underflow를 계산한다.
    //
    // 이 함수는 단 하나의 consumer thread에서만 호출해야 한다.
    bool tryPop(float* output) noexcept {
        if (output == nullptr) {
            return false;
        }

        // readPosition은 consumer만 수정하므로 relaxed load로 충분하다.
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_relaxed);

        // Producer가 slot 복사를 마친 뒤 release-store한 write position을
        // acquire-load하여 block 내용이 consumer에게 보이도록 한다.
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_acquire);
        if (readPosition == writePosition) {
            return false;
        }

        const std::size_t slotIndex = readPosition % CapacityBlocks;
        std::copy_n(blocks_[slotIndex].begin(), BlockFrames, output);

        // Block 복사가 끝난 뒤 read position을 release-store한다. Producer는
        // 이 값을 acquire-load한 후에만 같은 slot을 재사용할 수 있다.
        readPosition_.store(
            readPosition + 1, std::memory_order_release);
        return true;
    }

    // std::array 형태로 가장 오래된 block을 읽는 편의 overload다.
    bool tryPop(AudioBlock& outputBlock) noexcept {
        return tryPop(outputBlock.data());
    }

    // Consumer가 block 내용을 복사할 필요 없이 가장 오래된 block을 버린다.
    // Stream 중 오래된 출력을 의도적으로 폐기하는 정책이 필요할 때 사용할 수
    // 있지만, 정상 GTCRN 경로에서는 사용하지 않고 overflow/underflow가 0인지
    // 확인해야 한다.
    bool tryDiscard() noexcept {
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_relaxed);
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_acquire);
        if (readPosition == writePosition) {
            return false;
        }

        // Consumer가 slot 데이터를 읽지 않더라도 이 position을 release하면
        // producer가 해당 slot을 안전하게 재사용할 수 있다.
        readPosition_.store(
            readPosition + 1, std::memory_order_release);
        return true;
    }

    // 관찰 시점에 queue 안에서 읽기를 기다리는 block 수를 반환한다.
    // 두 position을 읽는 사이에 다른 thread가 진행할 수 있으므로 모니터링용
    // snapshot이며, tryPush/tryPop 가능 여부를 예약하거나 보장하지 않는다.
    std::size_t size() const noexcept {
        // read를 먼저 읽으면 consumer가 이후 더 진행해도 결과는 실제 크기를
        // 일시적으로 크게 보는 방향이다. Producer도 동시에 진행할 수 있으므로
        // 방어적으로 CapacityBlocks 이하로 제한한다.
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_acquire);
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_acquire);
        return std::min(writePosition - readPosition, CapacityBlocks);
    }

    // 관찰 시점에 추가로 기록할 수 있는 block 수를 반환한다. 진단용 값이며
    // 반환 직후 producer/consumer 진행에 따라 달라질 수 있다.
    std::size_t freeSpace() const noexcept {
        return CapacityBlocks - size();
    }

    // 관찰 시점의 queue가 비어 있는지 반환한다. 실제 pop 성공 여부를 결정할
    // 때는 별도의 empty 확인 후 pop하지 말고 tryPop() 반환값을 직접 사용한다.
    bool empty() const noexcept {
        const std::size_t readPosition =
            readPosition_.load(std::memory_order_acquire);
        const std::size_t writePosition =
            writePosition_.load(std::memory_order_acquire);
        return readPosition == writePosition;
    }

    // 관찰 시점의 queue가 가득 찼는지 반환한다. 실제 push 가능 여부는
    // tryPush()가 원자적으로 사용하는 position snapshot으로 판단한다.
    bool full() const noexcept {
        return size() == CapacityBlocks;
    }

    // 현재까지 producer가 publish한 단조 증가 block position을 반환한다.
    // 진단과 wrap-around 테스트용이며 slot index와 동일하지 않다.
    std::size_t producerPosition() const noexcept {
        return writePosition_.load(std::memory_order_acquire);
    }

    // 현재까지 consumer가 반환한 단조 증가 block position을 반환한다.
    std::size_t consumerPosition() const noexcept {
        return readPosition_.load(std::memory_order_acquire);
    }

    // Queue의 모든 slot과 position을 초기 상태로 되돌린다.
    //
    // 매우 중요:
    //   이 함수는 producer와 consumer가 완전히 정지하고, 해당 thread가 더는
    //   tryPush/tryPop을 실행하지 않는 것이 보장된 control thread에서만
    //   호출해야 한다. 실행 중 호출하면 slot 데이터와 position에 data race가
    //   발생할 수 있다.
    void clear() noexcept {
        for (AudioBlock& block : blocks_) {
            block.fill(0.0F);
        }

        // 동시 접근이 없는 제어 구간이므로 relaxed store로 충분하다.
        writePosition_.store(0, std::memory_order_relaxed);
        readPosition_.store(0, std::memory_order_relaxed);
    }

private:
    // Producer와 consumer가 실제 audio sample을 교환하는 고정 크기 ring
    // storage다. 생성 후 크기가 변하지 않으며 heap allocation을 사용하지 않는다.
    alignas(kCacheLineBytes)
        std::array<AudioBlock, CapacityBlocks> blocks_{};

    // Producer만 증가시키는 단조 write position이다. Release-store를 통해
    // 완성된 slot을 consumer에게 publish한다.
    alignas(kCacheLineBytes)
        std::atomic<std::size_t> writePosition_{0};

    // Consumer만 증가시키는 단조 read position이다. Release-store를 통해
    // 소비가 끝난 slot을 producer가 재사용할 수 있게 한다.
    alignas(kCacheLineBytes)
        std::atomic<std::size_t> readPosition_{0};
};

// 현재 프로젝트의 실제 오디오 callback 조건에 사용하는 기본 queue type이다.
// 128 frames × 16 blocks는 48 kHz에서 약 42.67 ms의 최대 저장 용량이다.
using RealtimeSpscAudioBlockQueue = SpscAudioBlockQueue<128, 16>;

// Queue 객체가 예외 없이 생성/파괴될 수 있는지 compile time에 확인한다.
static_assert(
    std::is_nothrow_default_constructible<
        RealtimeSpscAudioBlockQueue>::value,
    "Realtime SPSC queue construction must not throw");
static_assert(
    std::is_nothrow_destructible<RealtimeSpscAudioBlockQueue>::value,
    "Realtime SPSC queue destruction must not throw");

}  // namespace voice
