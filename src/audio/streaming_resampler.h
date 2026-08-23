#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace voice {

// 실제 오디오 장치와 GTCRN 모델 사이에서 사용하는 고정 형식이다.
//
// 장치: 48 kHz
// 모델: 16 kHz
// 비율: 정확히 3:1
//
// 127-tap 대칭 FIR의 group delay는 (127 - 1) / 2 = 63개의
// 48 kHz sample이다. 시간으로는 63 / 48000 = 1.3125 ms이며,
// 16 kHz 시간축에서는 정확히 21 samples에 해당한다.
struct StreamingResamplerFormat {
    static constexpr std::size_t kDeviceSampleRate = 48000;
    static constexpr std::size_t kModelSampleRate = 16000;
    static constexpr std::size_t kRateFactor =
        kDeviceSampleRate / kModelSampleRate;

    static constexpr std::size_t kFilterTaps = 127;
    static constexpr std::size_t kFilterGroupDelayDeviceSamples =
        (kFilterTaps - 1) / 2;
    static constexpr std::size_t kFilterGroupDelayModelSamples =
        kFilterGroupDelayDeviceSamples / kRateFactor;
};

static_assert(
    StreamingResamplerFormat::kDeviceSampleRate %
            StreamingResamplerFormat::kModelSampleRate ==
        0,
    "The current resampler requires an integer sample-rate ratio");
static_assert(
    StreamingResamplerFormat::kFilterGroupDelayDeviceSamples %
            StreamingResamplerFormat::kRateFactor ==
        0,
    "The FIR delay must align with the 16 kHz sample grid");

// process() 한 번의 처리 결과다.
//
// inputConsumed:
//   실제로 내부 상태에 저장하여 소비한 입력 sample 수다.
//
// outputProduced:
//   호출자가 제공한 출력 버퍼에 실제로 기록한 sample 수다.
//
// 출력 버퍼가 부족하면 process()는 안전한 sample 경계에서 중단한다.
// 이 경우 inputConsumed가 요청한 inputCount보다 작아지므로, 호출자는 남은
// 입력을 더 큰 출력 버퍼와 함께 다시 전달할 수 있다.
struct ResampleResult {
    std::size_t inputConsumed = 0;
    std::size_t outputProduced = 0;
};

// 48 kHz mono float 스트림을 16 kHz mono float 스트림으로 변환한다.
//
// 입력은 WASAPI callback처럼 128 samples 등 어떤 크기로 나누어 전달해도
// 된다. 128은 3으로 나누어떨어지지 않으므로 호출별 출력은 43, 43, 42처럼
// 달라질 수 있지만, 세 호출의 합은 정확히 128개의 16 kHz sample이 된다.
// block 경계의 FIR history와 decimation phase는 객체 내부에 유지된다.
class StreamingResampler48To16 {
public:
    StreamingResampler48To16();
    ~StreamingResampler48To16();

    StreamingResampler48To16(const StreamingResampler48To16&) = delete;
    StreamingResampler48To16& operator=(
        const StreamingResampler48To16&) = delete;
    StreamingResampler48To16(StreamingResampler48To16&&) noexcept;
    StreamingResampler48To16& operator=(
        StreamingResampler48To16&&) noexcept;

    // FIR history, 3:1 decimation phase, 누적 sample 수를 초기 상태로 되돌린다.
    // 새 음성 스트림을 시작할 때 호출한다.
    void reset() noexcept;

    // 현재 phase에서 inputCount를 모두 소비할 때 생성될 정확한 출력 수다.
    // 호출자는 이 값만큼 output 공간을 준비하면 입력을 한 번에 모두 처리할
    // 수 있다. reset 직후 128 samples를 넣으면 43을 반환한다.
    std::size_t expectedOutputSamples(
        std::size_t inputCount) const noexcept;

    // 48 kHz 입력을 저역통과 필터링한 후 3개당 1개 비율로 출력한다.
    //
    // - inputCount가 0이면 input은 nullptr이어도 된다.
    // - outputCapacity가 0이면 output은 nullptr이어도 된다.
    // - 그 외의 nullptr 인수는 잘못된 호출로 보고 {0, 0}을 반환한다.
    // - 함수 내부에서는 동적 메모리 할당, lock, 파일 입출력을 하지 않는다.
    ResampleResult process(
        const float* input,
        std::size_t inputCount,
        float* output,
        std::size_t outputCapacity) noexcept;

    std::uint64_t processedInputSamples() const noexcept;
    std::uint64_t producedOutputSamples() const noexcept;

    // Filter delay를 각 시간축의 sample 수로 반환한다.
    std::size_t inputLatencySamples() const noexcept;
    std::size_t outputLatencySamples() const noexcept;

    // FIR history와 계수에 NaN/Inf가 들어갔는지 진단한다.
    bool stateIsFinite() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// 16 kHz mono float 스트림을 48 kHz mono float 스트림으로 변환한다.
//
// 각 입력 sample마다 정확히 3개의 출력 sample을 만든다. 실제로 zero를 두
// 개 삽입한 48 kHz 신호 전체를 계산하지 않고, FIR 계수를 세 phase로 나눈
// polyphase 구조로 필요한 출력만 직접 계산한다.
class StreamingResampler16To48 {
public:
    StreamingResampler16To48();
    ~StreamingResampler16To48();

    StreamingResampler16To48(const StreamingResampler16To48&) = delete;
    StreamingResampler16To48& operator=(
        const StreamingResampler16To48&) = delete;
    StreamingResampler16To48(StreamingResampler16To48&&) noexcept;
    StreamingResampler16To48& operator=(
        StreamingResampler16To48&&) noexcept;

    // FIR history와 누적 sample 수를 초기화한다.
    void reset() noexcept;

    // inputCount를 모두 처리하는 데 필요한 정확한 48 kHz 출력 크기다.
    static std::size_t expectedOutputSamples(
        std::size_t inputCount) noexcept;

    // 16 kHz 입력 하나를 소비할 때 48 kHz 출력 3개를 한 묶음으로 기록한다.
    // 출력 공간이 3개보다 적게 남으면 해당 입력을 소비하지 않고 중단한다.
    // 함수 내부에서는 동적 메모리 할당, lock, 파일 입출력을 하지 않는다.
    ResampleResult process(
        const float* input,
        std::size_t inputCount,
        float* output,
        std::size_t outputCapacity) noexcept;

    std::uint64_t processedInputSamples() const noexcept;
    std::uint64_t producedOutputSamples() const noexcept;

    std::size_t inputLatencySamples() const noexcept;
    std::size_t outputLatencySamples() const noexcept;
    bool stateIsFinite() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voice
