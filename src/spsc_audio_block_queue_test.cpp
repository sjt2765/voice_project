// 이 파일은 오디오 callback thread와 GTCRN worker thread 사이에서 사용할
// SpscAudioBlockQueue의 정확성과 동시 접근 안전성을 실제 실행으로 검증한다.
//
// 테스트 범위:
//   1. 생성 직후의 empty/size/free-space 상태와 nullptr 거부
//   2. 지정한 모든 slot 사용, full 상태에서 기존 block 보호, FIFO 순서
//   3. ring slot이 여러 번 순환하는 wrap-around 상황의 순서 보존
//   4. silence block, discard, clear 및 재사용 동작
//   5. producer thread 한 개와 consumer thread 한 개의 장시간 동시 전송
//
// 동시성 테스트는 실제 파이프라인과 같은 128-sample/16-block queue를 사용한다.
// 각 sample에 block 번호와 sample 위치로 만든 결정적 값을 기록하여, consumer가
// 누락·중복·순서 변경·부분 복사를 sample 단위로 검출한다. Queue가 full/empty일
// 때는 block하지 않고 재시도하므로 실제 tryPush/tryPop 계약도 함께 검증한다.

#include "audio/spsc_audio_block_queue.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

// 실제 callback/worker 연결에 사용할 queue 형식을 테스트에서도 그대로 사용한다.
using RealtimeQueue = voice::RealtimeSpscAudioBlockQueue;

// 테스트 실행 옵션을 한곳에 모은다. transferBlocks는 동시성 구간에서 전달할
// block 수이고, timeoutSeconds는 결함이 있을 때 테스트가 무한 대기하지 않도록
// producer와 consumer가 공유하는 최대 실행시간이다.
struct TestOptions {
    std::size_t transferBlocks = 250000;
    double timeoutSeconds = 30.0;
    bool showHelp = false;
};

// 동시성 테스트에서 처음 발견한 실패 원인을 thread-safe하게 공유하기 위한 값이다.
// 여러 thread가 거의 동시에 실패를 감지해도 compare_exchange로 최초 원인만 남긴다.
enum class ConcurrentFailure : int {
    kNone = 0,
    kProducerTimeout = 1,
    kConsumerTimeout = 2,
    kDataMismatch = 3,
};

// Producer/consumer 실행이 끝난 뒤 main thread에서 출력할 통계와 검증 결과다.
// 각 worker가 자신에게 할당된 필드만 기록하고, 두 thread를 join한 후 읽는다.
struct ConcurrentResult {
    bool passed = false;
    ConcurrentFailure failure = ConcurrentFailure::kNone;
    std::size_t producedBlocks = 0;
    std::size_t consumedBlocks = 0;
    std::uint64_t producerFullRetries = 0;
    std::uint64_t consumerEmptyRetries = 0;
    std::size_t observedHighWaterBlocks = 0;
    std::size_t mismatchBlock = 0;
    std::size_t mismatchSample = 0;
    float mismatchExpected = 0.0F;
    float mismatchActual = 0.0F;
    std::size_t finalProducerPosition = 0;
    std::size_t finalConsumerPosition = 0;
    std::size_t finalQueueSize = 0;
    double elapsedMilliseconds = 0.0;
};

// 명령행에 표시할 실행 방법과 기본값을 출력한다.
void printUsage(const char* executableName) {
    std::cout
        << "Usage: " << executableName
        << " [--blocks N] [--timeout-seconds S]\n\n"
        << "  --blocks N            Concurrent blocks to transfer"
        << " (default: 250000)\n"
        << "  --timeout-seconds S   Shared stress-test timeout"
        << " (default: 30)\n"
        << "  --help                Show this message\n";
}

// 부호 없는 정수 옵션을 변환하고 문자열 전체가 올바른 숫자인지 확인한다.
// 0은 유효한 block 수가 아니므로 명확한 오류로 처리한다.
std::size_t parsePositiveSize(
    const std::string& text,
    const std::string& optionName) {
    std::size_t parsedCharacters = 0;
    const unsigned long long parsedValue =
        std::stoull(text, &parsedCharacters, 10);

    if (parsedCharacters != text.size() || parsedValue == 0 ||
        parsedValue > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            optionName + " must be a positive integer");
    }

    return static_cast<std::size_t>(parsedValue);
}

// 양의 실수로 표현된 timeout 값을 변환하고 NaN/무한대/0을 거부한다.
double parsePositiveSeconds(
    const std::string& text,
    const std::string& optionName) {
    std::size_t parsedCharacters = 0;
    const double parsedValue = std::stod(text, &parsedCharacters);

    if (parsedCharacters != text.size() || !std::isfinite(parsedValue) ||
        parsedValue <= 0.0) {
        throw std::invalid_argument(
            optionName + " must be a positive finite number");
    }

    return parsedValue;
}

// 명령행에서 장시간 전송량과 timeout을 읽는다. 알 수 없는 옵션이나 값이 빠진
// 옵션은 조용히 무시하지 않고 예외를 발생시켜 잘못된 테스트 실행을 방지한다.
TestOptions parseOptions(int argc, char** argv) {
    TestOptions options;

    for (int argumentIndex = 1; argumentIndex < argc; ++argumentIndex) {
        const std::string argument = argv[argumentIndex];

        if (argument == "--help" || argument == "-h") {
            options.showHelp = true;
        } else if (argument == "--blocks") {
            if (argumentIndex + 1 >= argc) {
                throw std::invalid_argument("--blocks requires a value");
            }
            options.transferBlocks = parsePositiveSize(
                argv[++argumentIndex], "--blocks");
        } else if (argument == "--timeout-seconds") {
            if (argumentIndex + 1 >= argc) {
                throw std::invalid_argument(
                    "--timeout-seconds requires a value");
            }
            options.timeoutSeconds = parsePositiveSeconds(
                argv[++argumentIndex], "--timeout-seconds");
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }

    return options;
}

// Block 번호와 block 내부 sample 위치를 0 이상 1 미만의 정확히 재현 가능한
// float 값으로 바꾼다. 정수 hash의 하위 24비트를 2^24로 나누기 때문에 같은
// 입력에 대해 두 thread가 동일한 IEEE-754 값을 만들며, 일반적인 유한 audio
// sample 범위 안에 있다.
float makeExpectedSample(
    std::size_t blockSequence,
    std::size_t sampleIndex) noexcept {
    std::uint32_t hash = static_cast<std::uint32_t>(blockSequence);
    hash ^= static_cast<std::uint32_t>(sampleIndex) * 0x9E3779B9U;
    hash ^= hash >> 16U;
    hash *= 0x7FEB352DU;
    hash ^= hash >> 15U;
    hash *= 0x846CA68BU;
    hash ^= hash >> 16U;

    constexpr float kInverse24BitRange = 1.0F / 16777216.0F;
    return static_cast<float>(hash & 0x00FFFFFFU) *
        kInverse24BitRange;
}

// 주어진 sequence에 해당하는 sample pattern을 block 전체에 기록한다.
// Producer는 매 전송 전에 이 함수를 호출하고 consumer는 같은 생성 규칙으로
// 수신 값을 확인한다.
template <typename AudioBlock>
void fillSequenceBlock(
    AudioBlock& block,
    std::size_t blockSequence) noexcept {
    for (std::size_t sampleIndex = 0;
         sampleIndex < block.size();
         ++sampleIndex) {
        block[sampleIndex] = makeExpectedSample(
            blockSequence, sampleIndex);
    }
}

// 수신 block의 모든 sample이 지정한 sequence pattern과 같은지 검사한다.
// 실패하면 어느 sample에서 예상값과 실제값이 달랐는지를 호출자에게 반환한다.
template <typename AudioBlock>
bool verifySequenceBlock(
    const AudioBlock& block,
    std::size_t blockSequence,
    std::size_t& mismatchSample,
    float& mismatchExpected,
    float& mismatchActual) noexcept {
    for (std::size_t sampleIndex = 0;
         sampleIndex < block.size();
         ++sampleIndex) {
        const float expected = makeExpectedSample(
            blockSequence, sampleIndex);
        if (block[sampleIndex] != expected) {
            mismatchSample = sampleIndex;
            mismatchExpected = expected;
            mismatchActual = block[sampleIndex];
            return false;
        }
    }

    return true;
}

// 생성 직후 queue 상태, 공개 상수, nullptr 처리와 empty pop의 비파괴 동작을
// 검사한다. 실패한 tryPop이 호출자의 output block을 변경하지 않는지도 확인한다.
bool testInitialStateAndInvalidPointers() {
    using Queue = voice::SpscAudioBlockQueue<8, 4>;
    Queue queue;
    Queue::AudioBlock output{};
    output.fill(-1.0F);

    const bool constantsAreCorrect =
        Queue::kBlockFrames == 8 &&
        Queue::kCapacityBlocks == 4 &&
        Queue::kCapacitySamples == 32;
    const bool initialStateIsCorrect =
        queue.empty() && !queue.full() && queue.size() == 0 &&
        queue.freeSpace() == 4 && queue.producerPosition() == 0 &&
        queue.consumerPosition() == 0;
    const bool nullPointersAreRejected =
        !queue.tryPush(static_cast<const float*>(nullptr)) &&
        !queue.tryPop(static_cast<float*>(nullptr));
    const bool emptyOperationsFail =
        !queue.tryPop(output) && !queue.tryDiscard();
    const bool failedPopPreservedOutput =
        std::all_of(
            output.begin(), output.end(),
            [](float sample) { return sample == -1.0F; });

    return constantsAreCorrect && initialStateIsCorrect &&
        nullPointersAreRejected && emptyOperationsFail &&
        failedPopPreservedOutput;
}

// Queue 용량 전체를 사용할 수 있는지, full에서 추가 push가 기존 데이터를
// 덮어쓰지 않는지, pop 순서가 FIFO인지 검사한다. 한 칸을 비워두는 ring buffer
// 구현 실수가 있으면 세 번째 또는 네 번째 push 단계에서 검출된다.
bool testCapacityAndFifoOrder() {
    using Queue = voice::SpscAudioBlockQueue<4, 3>;
    Queue queue;
    Queue::AudioBlock input{};
    Queue::AudioBlock output{};

    for (std::size_t sequence = 0;
         sequence < Queue::kCapacityBlocks;
         ++sequence) {
        fillSequenceBlock(input, sequence);
        if (!queue.tryPush(input)) {
            return false;
        }
    }

    fillSequenceBlock(input, Queue::kCapacityBlocks);
    if (!queue.full() || queue.size() != Queue::kCapacityBlocks ||
        queue.freeSpace() != 0 || queue.tryPush(input)) {
        return false;
    }

    for (std::size_t sequence = 0;
         sequence < Queue::kCapacityBlocks;
         ++sequence) {
        if (!queue.tryPop(output)) {
            return false;
        }

        std::size_t mismatchSample = 0;
        float mismatchExpected = 0.0F;
        float mismatchActual = 0.0F;
        if (!verifySequenceBlock(
                output,
                sequence,
                mismatchSample,
                mismatchExpected,
                mismatchActual)) {
            return false;
        }
    }

    return queue.empty() && queue.size() == 0 &&
        queue.producerPosition() == Queue::kCapacityBlocks &&
        queue.consumerPosition() == Queue::kCapacityBlocks;
}

// Ring storage의 물리 slot보다 훨씬 많은 block을 순차적으로 push/pop하여 modulo
// index가 반복해서 처음으로 돌아오는 상황을 검증한다. Queue를 가득 채웠다가
// 절반만 소비하는 패턴을 섞어 slot 재사용 시 아직 읽지 않은 데이터가 보존되는지
// 확인한다.
bool testSequentialWrapAround() {
    using Queue = voice::SpscAudioBlockQueue<8, 4>;
    Queue queue;
    Queue::AudioBlock input{};
    Queue::AudioBlock output{};

    constexpr std::size_t kCycles = 4096;
    std::size_t nextProducedSequence = 0;
    std::size_t nextConsumedSequence = 0;

    for (std::size_t cycle = 0; cycle < kCycles; ++cycle) {
        for (std::size_t blockIndex = 0; blockIndex < 4; ++blockIndex) {
            fillSequenceBlock(input, nextProducedSequence++);
            if (!queue.tryPush(input)) {
                return false;
            }
        }

        for (std::size_t blockIndex = 0; blockIndex < 2; ++blockIndex) {
            if (!queue.tryPop(output)) {
                return false;
            }
            std::size_t mismatchSample = 0;
            float mismatchExpected = 0.0F;
            float mismatchActual = 0.0F;
            if (!verifySequenceBlock(
                    output,
                    nextConsumedSequence++,
                    mismatchSample,
                    mismatchExpected,
                    mismatchActual)) {
                return false;
            }
        }

        for (std::size_t blockIndex = 0; blockIndex < 2; ++blockIndex) {
            fillSequenceBlock(input, nextProducedSequence++);
            if (!queue.tryPush(input)) {
                return false;
            }
        }

        for (std::size_t blockIndex = 0; blockIndex < 4; ++blockIndex) {
            if (!queue.tryPop(output)) {
                return false;
            }
            std::size_t mismatchSample = 0;
            float mismatchExpected = 0.0F;
            float mismatchActual = 0.0F;
            if (!verifySequenceBlock(
                    output,
                    nextConsumedSequence++,
                    mismatchSample,
                    mismatchExpected,
                    mismatchActual)) {
                return false;
            }
        }
    }

    return queue.empty() &&
        nextProducedSequence == nextConsumedSequence &&
        queue.producerPosition() == nextProducedSequence &&
        queue.consumerPosition() == nextConsumedSequence;
}

// silence 전용 push가 정확히 0인 block을 만들고, discard가 가장 오래된 block
// 하나만 제거하며, clear가 position과 상태를 초기화한 후 queue를 다시 사용할 수
// 있게 만드는지 검사한다. clear는 두 worker가 없는 단일 thread 구간에서 호출한다.
bool testSilenceDiscardClearAndReuse() {
    using Queue = voice::SpscAudioBlockQueue<16, 4>;
    Queue queue;
    Queue::AudioBlock input{};
    Queue::AudioBlock output{};

    fillSequenceBlock(input, 10);
    if (!queue.tryPush(input) || !queue.tryPushSilence() ||
        !queue.tryDiscard() || !queue.tryPop(output)) {
        return false;
    }

    const bool silenceIsZero = std::all_of(
        output.begin(), output.end(),
        [](float sample) { return sample == 0.0F; });
    if (!silenceIsZero || !queue.empty()) {
        return false;
    }

    fillSequenceBlock(input, 20);
    if (!queue.tryPush(input)) {
        return false;
    }
    queue.clear();

    if (!queue.empty() || queue.size() != 0 ||
        queue.producerPosition() != 0 ||
        queue.consumerPosition() != 0) {
        return false;
    }

    fillSequenceBlock(input, 30);
    if (!queue.tryPush(input) || !queue.tryPop(output)) {
        return false;
    }

    std::size_t mismatchSample = 0;
    float mismatchExpected = 0.0F;
    float mismatchActual = 0.0F;
    return verifySequenceBlock(
               output,
               30,
               mismatchSample,
               mismatchExpected,
               mismatchActual) &&
        queue.empty();
}

// 여러 thread가 거의 동시에 실패를 감지할 때 최초 실패 코드만 원자적으로
// 기록한다. 이미 다른 실패가 기록되어 있으면 기존 원인을 유지한다.
void recordFirstFailure(
    std::atomic<int>& failureCode,
    ConcurrentFailure failure) noexcept {
    int expectedNoFailure = static_cast<int>(ConcurrentFailure::kNone);
    failureCode.compare_exchange_strong(
        expectedNoFailure,
        static_cast<int>(failure),
        std::memory_order_acq_rel,
        std::memory_order_acquire);
}

// 실제 형식의 queue를 producer thread와 consumer thread가 동시에 사용하도록
// 실행한다. Producer는 sequence block을 생성하고, consumer는 모든 sample을
// 즉시 검증한다. Full/empty는 정상적인 순간 상태이므로 retry 횟수만 통계로
// 기록하며, timeout·데이터 불일치·최종 position 불일치를 실패로 판정한다.
ConcurrentResult runConcurrentStressTest(
    std::size_t transferBlocks,
    double timeoutSeconds) {
    RealtimeQueue queue;
    ConcurrentResult result;

    // 두 thread가 생성된 뒤 최대한 비슷한 시점에 시작하도록 하는 start gate다.
    std::atomic<bool> startRequested{false};

    // 최초 동시성 실패 원인을 나타내며 kNone인 동안만 정상 처리를 계속한다.
    std::atomic<int> failureCode{
        static_cast<int>(ConcurrentFailure::kNone)};

    // 모든 thread가 공유하는 절대 종료 시각이다. Queue 결함이 있어 한쪽이 더는
    // 진행하지 못하는 경우에도 테스트 프로세스가 영원히 대기하지 않게 한다.
    const auto timeoutDuration = std::chrono::duration<double>(
        timeoutSeconds);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            timeoutDuration);

    // Producer만 기록하는 지역 통계다. join 이후 result로 복사하므로 별도의
    // atomic이 필요하지 않다.
    std::size_t producedBlocks = 0;
    std::uint64_t producerFullRetries = 0;
    std::size_t observedHighWaterBlocks = 0;

    // Consumer만 기록하는 지역 통계와 mismatch 진단값이다.
    std::size_t consumedBlocks = 0;
    std::uint64_t consumerEmptyRetries = 0;
    std::size_t mismatchBlock = 0;
    std::size_t mismatchSample = 0;
    float mismatchExpected = 0.0F;
    float mismatchActual = 0.0F;

    // Producer thread는 queue의 유일한 write position 수정자다. Full이면 기존
    // block을 덮어쓰지 않고 yield 후 같은 sequence를 다시 시도한다.
    std::thread producer([&]() {
        while (!startRequested.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        RealtimeQueue::AudioBlock inputBlock{};
        for (std::size_t sequence = 0;
             sequence < transferBlocks;
             ++sequence) {
            if (failureCode.load(std::memory_order_acquire) !=
                static_cast<int>(ConcurrentFailure::kNone)) {
                return;
            }

            fillSequenceBlock(inputBlock, sequence);
            while (!queue.tryPush(inputBlock)) {
                ++producerFullRetries;
                if (failureCode.load(std::memory_order_acquire) !=
                    static_cast<int>(ConcurrentFailure::kNone)) {
                    return;
                }

                // 매 retry마다 고해상도 시계를 읽는 비용을 피하면서도 timeout을
                // 충분히 빠르게 감지하도록 1024회마다 절대 시각을 확인한다.
                if ((producerFullRetries & 1023ULL) == 0ULL &&
                    std::chrono::steady_clock::now() >= deadline) {
                    recordFirstFailure(
                        failureCode,
                        ConcurrentFailure::kProducerTimeout);
                    return;
                }
                std::this_thread::yield();
            }

            producedBlocks = sequence + 1;
            observedHighWaterBlocks = std::max(
                observedHighWaterBlocks, queue.size());
        }
    });

    // Consumer thread는 queue의 유일한 read position 수정자다. Empty이면 다음
    // block이 publish될 때까지 yield하며, 수신 성공 시 sequence 전체를 검사한다.
    std::thread consumer([&]() {
        while (!startRequested.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        RealtimeQueue::AudioBlock outputBlock{};
        for (std::size_t sequence = 0;
             sequence < transferBlocks;
             ++sequence) {
            while (!queue.tryPop(outputBlock)) {
                ++consumerEmptyRetries;
                if (failureCode.load(std::memory_order_acquire) !=
                    static_cast<int>(ConcurrentFailure::kNone)) {
                    return;
                }

                if ((consumerEmptyRetries & 1023ULL) == 0ULL &&
                    std::chrono::steady_clock::now() >= deadline) {
                    recordFirstFailure(
                        failureCode,
                        ConcurrentFailure::kConsumerTimeout);
                    return;
                }
                std::this_thread::yield();
            }

            if (!verifySequenceBlock(
                    outputBlock,
                    sequence,
                    mismatchSample,
                    mismatchExpected,
                    mismatchActual)) {
                mismatchBlock = sequence;
                recordFirstFailure(
                    failureCode,
                    ConcurrentFailure::kDataMismatch);
                return;
            }

            consumedBlocks = sequence + 1;
        }
    });

    const auto startTime = std::chrono::steady_clock::now();
    startRequested.store(true, std::memory_order_release);
    producer.join();
    consumer.join();
    const auto endTime = std::chrono::steady_clock::now();

    result.failure = static_cast<ConcurrentFailure>(
        failureCode.load(std::memory_order_acquire));
    result.producedBlocks = producedBlocks;
    result.consumedBlocks = consumedBlocks;
    result.producerFullRetries = producerFullRetries;
    result.consumerEmptyRetries = consumerEmptyRetries;
    result.observedHighWaterBlocks = observedHighWaterBlocks;
    result.mismatchBlock = mismatchBlock;
    result.mismatchSample = mismatchSample;
    result.mismatchExpected = mismatchExpected;
    result.mismatchActual = mismatchActual;
    result.finalProducerPosition = queue.producerPosition();
    result.finalConsumerPosition = queue.consumerPosition();
    result.finalQueueSize = queue.size();
    result.elapsedMilliseconds =
        std::chrono::duration<double, std::milli>(
            endTime - startTime).count();

    result.passed =
        result.failure == ConcurrentFailure::kNone &&
        result.producedBlocks == transferBlocks &&
        result.consumedBlocks == transferBlocks &&
        result.finalProducerPosition == transferBlocks &&
        result.finalConsumerPosition == transferBlocks &&
        result.finalQueueSize == 0 && queue.empty();

    return result;
}

// 각 독립 검사의 이름과 PASS/FAIL을 같은 형식으로 출력하고 전체 판정 변수에
// 누적한다. 한 검사가 실패해도 나머지 검사를 계속 실행하여 진단 정보를 남긴다.
void printCheck(
    const std::string& name,
    bool passed,
    bool& allChecksPassed) {
    std::cout << name << ": " << (passed ? "PASS" : "FAIL") << '\n';
    allChecksPassed = allChecksPassed && passed;
}

// ConcurrentFailure 값을 사용자가 이해할 수 있는 짧은 문자열로 바꾼다.
const char* failureName(ConcurrentFailure failure) noexcept {
    switch (failure) {
    case ConcurrentFailure::kNone:
        return "none";
    case ConcurrentFailure::kProducerTimeout:
        return "producer timeout";
    case ConcurrentFailure::kConsumerTimeout:
        return "consumer timeout";
    case ConcurrentFailure::kDataMismatch:
        return "data mismatch";
    }
    return "unknown";
}

}  // namespace

// 명령행을 해석하고 단일 thread 구조 검사와 실제 producer/consumer stress
// 검사를 순서대로 실행한다. 모든 검사가 통과하면 0, 검증 실패는 1, 잘못된
// 명령행은 2를 반환하여 자동화된 빌드에서도 성공 여부를 판별할 수 있게 한다.
int main(int argc, char** argv) {
    try {
        const TestOptions options = parseOptions(argc, argv);
        if (options.showHelp) {
            printUsage(argv[0]);
            return 0;
        }

        std::cout << "[SPSC Audio Block Queue test]\n"
                  << "Block format: "
                  << RealtimeQueue::kBlockFrames << " float samples\n"
                  << "Queue capacity: "
                  << RealtimeQueue::kCapacityBlocks << " blocks / "
                  << RealtimeQueue::kCapacitySamples << " samples\n"
                  << "Concurrent transfer: "
                  << options.transferBlocks << " blocks / "
                  << options.transferBlocks *
                         RealtimeQueue::kBlockFrames
                  << " samples\n"
                  << "Timeout: " << options.timeoutSeconds << " s\n\n";

        const bool initialStatePassed =
            testInitialStateAndInvalidPointers();
        const bool capacityAndFifoPassed =
            testCapacityAndFifoOrder();
        const bool wrapAroundPassed =
            testSequentialWrapAround();
        const bool lifecyclePassed =
            testSilenceDiscardClearAndReuse();
        const ConcurrentResult concurrentResult =
            runConcurrentStressTest(
                options.transferBlocks,
                options.timeoutSeconds);

        const double elapsedSeconds =
            concurrentResult.elapsedMilliseconds / 1000.0;
        const double blocksPerSecond = elapsedSeconds > 0.0
            ? static_cast<double>(concurrentResult.consumedBlocks) /
                  elapsedSeconds
            : 0.0;
        const double samplesPerSecond = blocksPerSecond *
            static_cast<double>(RealtimeQueue::kBlockFrames);

        std::cout << std::fixed << std::setprecision(3)
                  << "[Concurrent statistics]\n"
                  << "Elapsed: "
                  << concurrentResult.elapsedMilliseconds << " ms\n"
                  << "Produced/consumed blocks: "
                  << concurrentResult.producedBlocks << "/"
                  << concurrentResult.consumedBlocks << '\n'
                  << "Final producer/consumer position: "
                  << concurrentResult.finalProducerPosition << "/"
                  << concurrentResult.finalConsumerPosition << '\n'
                  << "Final queue size: "
                  << concurrentResult.finalQueueSize << " blocks\n"
                  << "Observed queue high-water: "
                  << concurrentResult.observedHighWaterBlocks << "/"
                  << RealtimeQueue::kCapacityBlocks << " blocks\n"
                  << "Producer full retries: "
                  << concurrentResult.producerFullRetries << '\n'
                  << "Consumer empty retries: "
                  << concurrentResult.consumerEmptyRetries << '\n'
                  << "Throughput: "
                  << blocksPerSecond << " blocks/s, "
                  << samplesPerSecond << " samples/s\n"
                  << "Failure reason: "
                  << failureName(concurrentResult.failure) << '\n';

        if (concurrentResult.failure ==
            ConcurrentFailure::kDataMismatch) {
            std::cout << std::setprecision(9)
                      << "Mismatch block/sample: "
                      << concurrentResult.mismatchBlock << "/"
                      << concurrentResult.mismatchSample << '\n'
                      << "Expected/actual sample: "
                      << concurrentResult.mismatchExpected << "/"
                      << concurrentResult.mismatchActual << '\n';
        }

        std::cout << "\n[Checks]\n";
        bool allChecksPassed = true;
        printCheck(
            "Initial state and invalid pointers",
            initialStatePassed,
            allChecksPassed);
        printCheck(
            "Full capacity and FIFO order",
            capacityAndFifoPassed,
            allChecksPassed);
        printCheck(
            "Sequential ring wrap-around",
            wrapAroundPassed,
            allChecksPassed);
        printCheck(
            "Silence/discard/clear/reuse",
            lifecyclePassed,
            allChecksPassed);
        printCheck(
            "Concurrent SPSC data integrity",
            concurrentResult.passed,
            allChecksPassed);

        if (!allChecksPassed) {
            std::cerr << "SPSC Audio Block Queue test failed.\n";
            return 1;
        }

        std::cout << "SPSC Audio Block Queue test passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        printUsage(argv[0]);
        return 2;
    }
}
