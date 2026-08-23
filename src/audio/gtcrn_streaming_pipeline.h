// 이 파일은 48 kHz 오디오 장치 형식과 16 kHz GTCRN 모델 사이의 전체
// Streaming 처리 경로를 하나의 클래스로 묶는 인터페이스를 정의한다.
//
// 처리 경로:
//   48 kHz mono float 입력 block
//     -> 48/16 kHz downsampler
//     -> 16 kHz 입력 FIFO
//     -> 256-sample Streaming STFT
//     -> GTCRN ONNX 또는 identity 처리
//     -> Streaming ISTFT
//     -> 16/48 kHz upsampler
//     -> 48 kHz 출력 FIFO
//     -> 입력과 같은 크기의 mono float 출력 block
//
// 이 클래스는 장치를 열지 않는 동기식 기준 구현이다. ONNX Runtime 호출은
// 내부적으로 실행시간 변동과 메모리 작업을 일으킬 수 있으므로, 최종 WASAPI
// callback에서 이 클래스를 그대로 호출하는 것이 목표는 아니다. 먼저 이
// 클래스로 데이터 흐름과 FIFO 시간축을 검증한 뒤 callback/worker thread
// 구조로 분리한다.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace voice {

// 파이프라인에서 어느 처리 구간까지 실행할지 선택한다.
enum class GtcrnStreamingPipelineMode {
    // 리샘플링과 FIFO만 연결한다. STFT와 GTCRN은 실행하지 않는다.
    kResampleOnly,

    // STFT 결과를 수정하지 않고 ISTFT로 전달한다. GTCRN을 제외한 전체
    // waveform frontend/backend와 FIFO 시간 정렬을 검증할 때 사용한다.
    kIdentity,

    // STFT spectrum을 GTCRN ONNX로 강화한 뒤 ISTFT에 전달한다.
    kEnhance,
};

// 로그와 테스트 출력에서 mode를 일관된 문자열로 표시한다.
const char* gtcrnStreamingPipelineModeName(
    GtcrnStreamingPipelineMode mode) noexcept;

// 파이프라인 생성 시 한 번 결정하고 스트림 도중에는 변경하지 않는 설정이다.
struct GtcrnStreamingPipelineConfiguration {
    // 한 번의 processBlock()에 전달할 48 kHz frame 수다. 현재 실제 장치
    // 실험과 같은 128 frames를 기본값으로 사용한다.
    std::size_t callbackFrames = 128;

    // ONNX Runtime intra-op thread 수다. 작은 stateful frame을 순차 처리하므로
    // 기준값은 1이다.
    int onnxThreads = 1;

    // 기본 실행은 실제 음성 강화 전체 경로다.
    GtcrnStreamingPipelineMode mode =
        GtcrnStreamingPipelineMode::kEnhance;
};

// 마지막 48 kHz callback block에서 각 처리 구간이 사용한 시간이다.
// 한 callback에서 GTCRN frame이 생성되지 않으면 STFT/ONNX/ISTFT/up 항목은
// 0이 된다. callback 6회마다 한 번씩 큰 값이 나타나는 것이 정상이다.
struct GtcrnStreamingPipelineBlockTiming {
    // 48 kHz 입력 block을 16 kHz로 변환한 시간이다.
    double downsampleMilliseconds = 0.0;

    // 256-sample waveform을 spectrum으로 변환한 시간이다.
    double stftMilliseconds = 0.0;

    // GTCRN ONNX 추론에 사용한 시간이다. identity/resample-only에서는 0이다.
    double onnxMilliseconds = 0.0;

    // Spectrum을 256-sample waveform으로 합성한 시간이다.
    double istftMilliseconds = 0.0;

    // 16 kHz 출력 block을 48 kHz로 변환한 시간이다.
    double upsampleMilliseconds = 0.0;

    // FIFO push/pop을 포함한 processBlock() 전체 실행시간이다.
    double totalMilliseconds = 0.0;
};

// 스트림 시작 또는 마지막 reset 이후 누적된 파이프라인 통계다.
struct GtcrnStreamingPipelineStatistics {
    // processBlock()이 정상적인 크기의 block을 처리한 횟수다.
    std::uint64_t callbacks = 0;

    // 파이프라인에 들어온 48 kHz 입력 sample의 누적 개수다.
    std::uint64_t deviceInputSamples = 0;

    // Downsampler가 생성하여 16 kHz 입력 FIFO에 전달한 sample 수다.
    std::uint64_t downsampledSamples = 0;

    // 입력 FIFO에서 256 samples를 꺼내 처리한 block 수다.
    std::uint64_t modelBlocks = 0;

    // 실제 Streaming STFT를 실행한 frame 수다.
    std::uint64_t stftFrames = 0;

    // 실제 GTCRN ONNX 추론을 실행한 frame 수다.
    std::uint64_t onnxFrames = 0;

    // ISTFT가 실제 시간축의 유효한 256-sample block을 반환한 횟수다.
    std::uint64_t validIstftBlocks = 0;

    // 시작 zero padding 때문에 ISTFT가 silence block을 반환한 횟수다.
    std::uint64_t startupIstftBlocks = 0;

    // Upsampler가 생성하여 48 kHz 출력 FIFO에 전달하려 한 sample 수다.
    std::uint64_t upsampledSamples = 0;

    // 호출자에게 항상 기록한 48 kHz 출력 sample 수다. FIFO underflow가
    // 발생하면 누락 위치에 기록한 silence도 이 값에 포함된다.
    std::uint64_t deviceOutputSamples = 0;

    // 공간 부족으로 입력 FIFO에 넣지 못한 16 kHz sample 수다.
    std::uint64_t inputFifoOverflowSamples = 0;

    // 크기를 확인한 뒤 pop에 실패한 입력 FIFO sample 수다. 정상적인 단일
    // thread 구현에서는 항상 0이어야 한다.
    std::uint64_t inputFifoUnderflowSamples = 0;

    // 공간 부족으로 출력 FIFO에 넣지 못한 48 kHz sample 수다.
    std::uint64_t outputFifoOverflowSamples = 0;

    // 출력 FIFO가 비어 있어 silence로 대체한 48 kHz sample 수다.
    std::uint64_t outputFifoUnderflowSamples = 0;

    // 전체 callback 처리시간이 callback 주기를 넘긴 횟수다.
    std::uint64_t deadlineMisses = 0;

    // Reset 이후 입력 FIFO가 가장 많이 차 있었던 sample 수다.
    std::size_t inputFifoHighWatermark = 0;

    // Reset 이후 출력 FIFO가 가장 많이 차 있었던 sample 수다.
    std::size_t outputFifoHighWatermark = 0;
};

class GtcrnStreamingPipeline {
public:
    // 현재 고정 배열이 처리할 수 있는 최대 48 kHz callback 크기다.
    static constexpr std::size_t kMaximumCallbackFrames = 480;

    // GTCRN 한 hop인 256개의 16 kHz sample과 같은 시간 길이의 48 kHz
    // sample 수다. 256 * 3 = 768 samples, 즉 16 ms다.
    static constexpr std::size_t kDeviceFramesPerModelBlock = 768;

    // 고정 FIFO 용량이다. 입력 FIFO는 여러 GTCRN hop, 출력 FIFO는 여러
    // 768-sample 생성 burst를 담을 수 있게 여유를 둔다.
    static constexpr std::size_t kInputFifoCapacity = 2048;
    static constexpr std::size_t kOutputFifoCapacity = 4096;

    // modelPath는 검증된 gtcrn_simple.onnx 경로다. identity나 resample-only
    // mode에서도 동일 객체로 mode별 결과를 비교할 수 있도록 모델 계약을
    // 생성 시 검증한다.
    explicit GtcrnStreamingPipeline(
        const std::filesystem::path& modelPath,
        GtcrnStreamingPipelineConfiguration configuration = {});
    ~GtcrnStreamingPipeline();

    GtcrnStreamingPipeline(const GtcrnStreamingPipeline&) = delete;
    GtcrnStreamingPipeline& operator=(
        const GtcrnStreamingPipeline&) = delete;
    GtcrnStreamingPipeline(GtcrnStreamingPipeline&&) = delete;
    GtcrnStreamingPipeline& operator=(
        GtcrnStreamingPipeline&&) = delete;

    // 모든 FIR history, FIFO, STFT/ISTFT overlap 상태, GTCRN cache와 통계를
    // 초기화한다. 첫 model block이 만들어질 때까지 underflow가 발생하지
    // 않도록 계산된 길이의 silence를 출력 FIFO에 미리 넣는다.
    void reset() noexcept;

    // GTCRN ONNX의 최초 graph/memory 준비 비용을 미리 실행한다. 워밍업에서
    // 변경된 cache가 실제 스트림에 섞이지 않도록 마지막에 전체 reset한다.
    void warmUp(std::size_t iterations);

    // 정확히 configuration.callbackFrames개의 48 kHz mono float block을
    // 받아 같은 크기의 출력 block을 만든다.
    //
    // 처리 순서는 입력 처리와 가능한 model frame 생성을 먼저 수행한 뒤 출력
    // FIFO를 읽는 방식이다. 입력/출력 포인터가 null이거나 frameCount가 설정과
    // 다르면 std::invalid_argument를 던진다. GTCRN ONNX 오류도 호출자에게
    // 전달되므로 오류 후에는 reset 또는 스트림 재생성이 필요하다.
    void processBlock(
        const float* input48k,
        float* output48k,
        std::size_t frameCount);

    const GtcrnStreamingPipelineConfiguration& configuration()
        const noexcept;
    const GtcrnStreamingPipelineStatistics& statistics() const noexcept;
    const GtcrnStreamingPipelineBlockTiming& lastBlockTiming()
        const noexcept;

    // 현재 FIFO에 대기 중인 sample 수다. 테스트와 지연/수위 진단에 사용한다.
    std::size_t inputFifoSamples() const noexcept;
    std::size_t outputFifoSamples() const noexcept;

    // 첫 model block이 준비되기 전에 출력할 초기 silence 길이다. 128-frame
    // 설정에서는 callback 5회분인 640 samples다.
    std::size_t startupSilenceSamples() const noexcept;

    // 설정된 callback 한 번의 실시간 시간 예산이다. 128 frames이면
    // 128/48000*1000 = 약 2.6667 ms다.
    double callbackBudgetMilliseconds() const noexcept;

    // Sticky finite 검사와 각 DSP 구성요소 상태를 함께 확인한다. 한 번이라도
    // NaN/Inf가 관찰되면 reset 전까지 false를 유지한다.
    bool stateIsFinite() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voice
