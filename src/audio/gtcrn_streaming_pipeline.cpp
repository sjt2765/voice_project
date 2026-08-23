// 이 파일은 gtcrn_streaming_pipeline.h에서 선언한 동기식 전체 오디오
// 파이프라인을 구현한다. 각 48 kHz callback block을 16 kHz GTCRN 시간축으로
// 변환하고, 256 samples가 모일 때마다 STFT/ONNX/ISTFT를 실행한 뒤 다시
// 48 kHz 출력 FIFO에 넣는다. 실제 오디오 장치는 사용하지 않으며 이후
// callback/worker thread 분리 전의 결정론적인 기준 구현으로 사용한다.

#include "audio/gtcrn_streaming_pipeline.h"

#include "audio/fixed_audio_fifo.h"
#include "audio/gtcrn_onnx_enhancer.h"
#include "audio/streaming_resampler.h"
#include "audio/streaming_stft.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace voice {
namespace {

using Clock = std::chrono::steady_clock;

// 최대 callback을 어느 decimation phase에서 받더라도 담을 수 있는 16 kHz
// 임시 출력 크기다. ceil(480 / 3) = 160 samples다.
constexpr std::size_t kMaximumDownsampledCallbackSamples =
    (GtcrnStreamingPipeline::kMaximumCallbackFrames +
     StreamingResamplerFormat::kRateFactor - 1) /
    StreamingResamplerFormat::kRateFactor;

using DownsampleBuffer =
    std::array<float, kMaximumDownsampledCallbackSamples>;
using UpsampleBuffer =
    std::array<float, GtcrnStreamingPipeline::kDeviceFramesPerModelBlock>;

// 두 시각 사이의 시간을 millisecond 단위 double로 변환한다.
double elapsedMilliseconds(
    Clock::time_point begin,
    Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// 배열 또는 포인터 구간에 NaN/Inf가 있는지 검사한다.
bool samplesAreFinite(const float* samples, std::size_t count) noexcept {
    if (samples == nullptr && count != 0) {
        return false;
    }
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(samples[index])) {
            return false;
        }
    }
    return true;
}

// Callback block과 768-sample model 출력 burst의 위상 차이를 고려하여
// output underflow를 막는 데 필요한 최소 시작 silence를 계산한다.
//
// Downsampler는 입력 index 0, 3, 6, ...에서 출력을 만들므로 누적 N개의
// 48 kHz 입력에서 생성되는 16 kHz sample은 ceil(N/3)개다. 매 callback 뒤
// 생성 가능한 256-sample model block 수와 지금까지 소비할 출력 sample 수의
// 최대 차이를 한 위상 주기 동안 구하면 필요한 prefill 크기가 된다.
std::size_t calculateStartupSilenceSamples(
    std::size_t callbackFrames) noexcept {
    constexpr std::size_t rate =
        StreamingResamplerFormat::kRateFactor;
    constexpr std::size_t modelHop = StreamingStftFormat::kHopSize;
    constexpr std::size_t deviceFramesPerModelBlock =
        GtcrnStreamingPipeline::kDeviceFramesPerModelBlock;

    const std::size_t phasePeriodCallbacks =
        deviceFramesPerModelBlock /
        std::gcd(deviceFramesPerModelBlock, callbackFrames);

    std::size_t requiredSilence = 0;
    for (std::size_t callback = 1;
         callback <= phasePeriodCallbacks;
         ++callback) {
        const std::size_t consumedDeviceSamples =
            callback * callbackFrames;
        const std::size_t producedModelSamples =
            (consumedDeviceSamples + rate - 1) / rate;
        const std::size_t completedModelBlocks =
            producedModelSamples / modelHop;
        const std::size_t generatedDeviceSamples =
            completedModelBlocks * deviceFramesPerModelBlock;

        if (consumedDeviceSamples > generatedDeviceSamples) {
            requiredSilence = std::max(
                requiredSilence,
                consumedDeviceSamples - generatedDeviceSamples);
        }
    }
    return requiredSilence;
}

// 생성 설정이 고정 배열 및 모델 계약 범위 안에 있는지 검사한다.
void validateConfiguration(
    const GtcrnStreamingPipelineConfiguration& configuration) {
    if (configuration.callbackFrames == 0 ||
        configuration.callbackFrames >
            GtcrnStreamingPipeline::kMaximumCallbackFrames) {
        throw std::invalid_argument(
            "GTCRN pipeline callbackFrames must be between 1 and 480");
    }
    if (configuration.onnxThreads <= 0) {
        throw std::invalid_argument(
            "GTCRN pipeline ONNX thread count must be positive");
    }

    switch (configuration.mode) {
    case GtcrnStreamingPipelineMode::kResampleOnly:
    case GtcrnStreamingPipelineMode::kIdentity:
    case GtcrnStreamingPipelineMode::kEnhance:
        break;
    default:
        throw std::invalid_argument("GTCRN pipeline mode is invalid");
    }

    const std::size_t startupSilence =
        calculateStartupSilenceSamples(configuration.callbackFrames);
    if (startupSilence > GtcrnStreamingPipeline::kOutputFifoCapacity) {
        throw std::invalid_argument(
            "GTCRN pipeline startup silence exceeds output FIFO capacity");
    }
}

// 멤버 초기화 목록에서 callbackFrames를 이용한 계산보다 먼저 설정을
// 검증할 수 있도록, 검증된 설정값을 그대로 반환한다.
GtcrnStreamingPipelineConfiguration validateAndReturnConfiguration(
    GtcrnStreamingPipelineConfiguration configuration) {
    validateConfiguration(configuration);
    return configuration;
}

}  // namespace

// mode 열거형을 테스트 및 로그에 사용하는 짧은 문자열로 변환한다.
const char* gtcrnStreamingPipelineModeName(
    GtcrnStreamingPipelineMode mode) noexcept {
    switch (mode) {
    case GtcrnStreamingPipelineMode::kResampleOnly:
        return "resample";
    case GtcrnStreamingPipelineMode::kIdentity:
        return "identity";
    case GtcrnStreamingPipelineMode::kEnhance:
        return "enhance";
    }
    return "unknown";
}

class GtcrnStreamingPipeline::Impl {
public:
    // 모델과 모든 DSP 객체를 한 번 생성한다. 처리 중 재생성하지 않는다.
    Impl(
        const std::filesystem::path& modelPath,
        GtcrnStreamingPipelineConfiguration configuration)
        : configuration_(validateAndReturnConfiguration(
              std::move(configuration))),
          enhancer_(modelPath, configuration_.onnxThreads),
          startupSilenceSamples_(calculateStartupSilenceSamples(
              configuration_.callbackFrames)),
          callbackBudgetMilliseconds_(
              1000.0 * static_cast<double>(configuration_.callbackFrames) /
              static_cast<double>(
                  StreamingResamplerFormat::kDeviceSampleRate)) {
        reset();
    }

    // 새 스트림이 이전 스트림의 FIR, FIFO, overlap-add 또는 GTCRN cache를
    // 이어받지 않도록 모든 상태를 초기화한다.
    void reset() noexcept {
        downsampler_.reset();
        upsampler_.reset();
        stft_.reset();
        istft_.reset();
        enhancer_.reset();

        inputFifo_.clear();
        outputFifo_.clear();
        downsampleBuffer_.fill(0.0F);
        modelInputBlock_.fill(0.0F);
        modelOutputBlock_.fill(0.0F);
        upsampleBuffer_.fill(0.0F);

        statistics_ = {};
        lastBlockTiming_ = {};
        allFinite_ = true;

        // 첫 256-sample model block은 48 kHz 입력 768 samples가 모여야
        // 생성된다. 그전 callback들이 출력할 silence를 미리 채운다.
        if (!outputFifo_.pushSilence(startupSilenceSamples_)) {
            // 생성 시 용량을 검증하므로 도달할 수 없는 방어 코드다.
            statistics_.outputFifoOverflowSamples += startupSilenceSamples_;
        }
        statistics_.outputFifoHighWatermark = outputFifo_.size();
    }

    // ONNX Runtime의 첫 실행 준비 비용을 실제 측정 전에 소모하고 전체
    // 파이프라인을 다시 초기 상태로 되돌린다.
    void warmUp(std::size_t iterations) {
        GtcrnOnnxEnhancer::SpectrumFrame silentSpectrum{};
        enhancer_.warmUp(silentSpectrum, iterations);
        reset();
    }

    // 48 kHz 입력 block 하나를 처리하고 동일 크기의 출력 block을 채운다.
    void processBlock(
        const float* input48k,
        float* output48k,
        std::size_t frameCount) {
        validateProcessArguments(input48k, output48k, frameCount);

        lastBlockTiming_ = {};
        const auto callbackStart = Clock::now();

        allFinite_ =
            allFinite_ && samplesAreFinite(input48k, frameCount);

        // 1) 장치 시간축의 입력을 GTCRN 시간축으로 변환한다.
        const auto downsampleStart = Clock::now();
        const ResampleResult downsampleResult = downsampler_.process(
            input48k,
            frameCount,
            downsampleBuffer_.data(),
            downsampleBuffer_.size());
        const auto downsampleEnd = Clock::now();
        lastBlockTiming_.downsampleMilliseconds =
            elapsedMilliseconds(downsampleStart, downsampleEnd);

        if (downsampleResult.inputConsumed != frameCount) {
            throw std::runtime_error(
                "GTCRN pipeline downsample output buffer is too small");
        }

        ++statistics_.callbacks;
        statistics_.deviceInputSamples += downsampleResult.inputConsumed;
        statistics_.downsampledSamples += downsampleResult.outputProduced;
        allFinite_ = allFinite_ && samplesAreFinite(
            downsampleBuffer_.data(), downsampleResult.outputProduced);

        // 2) 42/43개씩 생성되는 16 kHz sample을 고정 FIFO에 누적한다.
        if (!inputFifo_.push(
                downsampleBuffer_.data(), downsampleResult.outputProduced)) {
            statistics_.inputFifoOverflowSamples +=
                downsampleResult.outputProduced;
        }
        statistics_.inputFifoHighWatermark = std::max(
            statistics_.inputFifoHighWatermark, inputFifo_.size());

        // 3) FIFO에 GTCRN hop인 256 samples가 모일 때마다 한 frame을
        // 처리한다. 현재 최대 callback이 480이므로 보통 0회 또는 1회지만,
        // while 구조로 만들어 설정 변경에도 sample을 남기지 않는다.
        while (inputFifo_.size() >= StreamingStftFormat::kHopSize) {
            processOneModelBlock();
        }

        // 4) 현재 callback이 요구하는 48 kHz 출력 수만큼 FIFO에서 꺼낸다.
        // 시작 prefill 또는 처리 지연이 부족하면 해당 위치를 silence로 채우고
        // underflow sample 수를 기록한다.
        for (std::size_t index = 0; index < frameCount; ++index) {
            float sample = 0.0F;
            if (!outputFifo_.pop(sample)) {
                ++statistics_.outputFifoUnderflowSamples;
                sample = 0.0F;
            }
            output48k[index] = sample;
        }
        statistics_.deviceOutputSamples += frameCount;

        allFinite_ =
            allFinite_ && samplesAreFinite(output48k, frameCount);

        const auto callbackEnd = Clock::now();
        lastBlockTiming_.totalMilliseconds =
            elapsedMilliseconds(callbackStart, callbackEnd);
        if (lastBlockTiming_.totalMilliseconds >
            callbackBudgetMilliseconds_) {
            ++statistics_.deadlineMisses;
        }
    }

    // 입력 FIFO에서 정확히 256 samples를 꺼내 선택된 mode로 처리한다.
    void processOneModelBlock() {
        for (std::size_t index = 0;
             index < modelInputBlock_.size();
             ++index) {
            if (!inputFifo_.pop(modelInputBlock_[index])) {
                // while 조건상 발생하지 않아야 하지만 sample 시간축을 유지하기
                // 위해 실패 위치에는 0을 넣고 통계에 남긴다.
                modelInputBlock_[index] = 0.0F;
                ++statistics_.inputFifoUnderflowSamples;
            }
        }
        ++statistics_.modelBlocks;
        allFinite_ = allFinite_ && samplesAreFinite(
            modelInputBlock_.data(), modelInputBlock_.size());

        if (configuration_.mode ==
            GtcrnStreamingPipelineMode::kResampleOnly) {
            // 리샘플러/FIFO만 검사하는 mode에서는 waveform을 그대로 다음
            // 리샘플러에 전달한다.
            modelOutputBlock_ = modelInputBlock_;
        } else {
            const auto stftStart = Clock::now();
            const StreamingSpectrumFrame& inputSpectrum =
                stft_.processBlock(modelInputBlock_);
            const auto stftEnd = Clock::now();
            lastBlockTiming_.stftMilliseconds +=
                elapsedMilliseconds(stftStart, stftEnd);
            ++statistics_.stftFrames;

            const StreamingSpectrumFrame* synthesisSpectrum =
                &inputSpectrum;
            if (configuration_.mode ==
                GtcrnStreamingPipelineMode::kEnhance) {
                const auto onnxStart = Clock::now();
                synthesisSpectrum = &enhancer_.processFrame(inputSpectrum);
                const auto onnxEnd = Clock::now();
                lastBlockTiming_.onnxMilliseconds +=
                    elapsedMilliseconds(onnxStart, onnxEnd);
                ++statistics_.onnxFrames;
            }

            const auto istftStart = Clock::now();
            const bool outputIsValid = istft_.processFrame(
                *synthesisSpectrum, modelOutputBlock_);
            const auto istftEnd = Clock::now();
            lastBlockTiming_.istftMilliseconds +=
                elapsedMilliseconds(istftStart, istftEnd);

            if (outputIsValid) {
                ++statistics_.validIstftBlocks;
            } else {
                // 첫 ISTFT head는 causal left padding 구간이다. processFrame이
                // 이미 zero로 채웠으며, 이 block도 반드시 upsample하여 전체
                // sample 수와 upsampler phase를 유지한다.
                ++statistics_.startupIstftBlocks;
            }
        }

        allFinite_ = allFinite_ && samplesAreFinite(
            modelOutputBlock_.data(), modelOutputBlock_.size());

        // 5) 256개의 16 kHz sample을 정확히 768개의 48 kHz sample로
        // 변환하고 출력 FIFO에 한 번에 넣는다.
        const auto upsampleStart = Clock::now();
        const ResampleResult upsampleResult = upsampler_.process(
            modelOutputBlock_.data(),
            modelOutputBlock_.size(),
            upsampleBuffer_.data(),
            upsampleBuffer_.size());
        const auto upsampleEnd = Clock::now();
        lastBlockTiming_.upsampleMilliseconds +=
            elapsedMilliseconds(upsampleStart, upsampleEnd);

        if (upsampleResult.inputConsumed != modelOutputBlock_.size() ||
            upsampleResult.outputProduced != upsampleBuffer_.size()) {
            throw std::runtime_error(
                "GTCRN pipeline upsampler violated the fixed 1:3 contract");
        }

        statistics_.upsampledSamples += upsampleResult.outputProduced;
        allFinite_ = allFinite_ && samplesAreFinite(
            upsampleBuffer_.data(), upsampleResult.outputProduced);

        if (!outputFifo_.push(
                upsampleBuffer_.data(), upsampleResult.outputProduced)) {
            statistics_.outputFifoOverflowSamples +=
                upsampleResult.outputProduced;
        }
        statistics_.outputFifoHighWatermark = std::max(
            statistics_.outputFifoHighWatermark, outputFifo_.size());
    }

    // processBlock의 고정 block 계약을 위반한 호출을 DSP 상태 변경 전에
    // 거부한다.
    void validateProcessArguments(
        const float* input48k,
        const float* output48k,
        std::size_t frameCount) const {
        if (input48k == nullptr || output48k == nullptr) {
            throw std::invalid_argument(
                "GTCRN pipeline input/output pointer must not be null");
        }
        if (frameCount != configuration_.callbackFrames) {
            throw std::invalid_argument(
                "GTCRN pipeline frameCount must match callbackFrames");
        }
    }

    const GtcrnStreamingPipelineConfiguration& configuration()
        const noexcept {
        return configuration_;
    }

    const GtcrnStreamingPipelineStatistics& statistics() const noexcept {
        return statistics_;
    }

    const GtcrnStreamingPipelineBlockTiming& lastBlockTiming()
        const noexcept {
        return lastBlockTiming_;
    }

    std::size_t inputFifoSamples() const noexcept {
        return inputFifo_.size();
    }

    std::size_t outputFifoSamples() const noexcept {
        return outputFifo_.size();
    }

    std::size_t startupSilenceSamples() const noexcept {
        return startupSilenceSamples_;
    }

    double callbackBudgetMilliseconds() const noexcept {
        return callbackBudgetMilliseconds_;
    }

    // Sticky finite 결과와 각 DSP 객체의 현재 상태를 함께 검사한다.
    bool stateIsFinite() const noexcept {
        return allFinite_ && downsampler_.stateIsFinite() &&
               upsampler_.stateIsFinite() && stft_.stateIsFinite() &&
               istft_.stateIsFinite() && enhancer_.stateIsFinite();
    }

private:
    // 생성 시 고정된 callback 크기, ONNX thread 수와 처리 mode다.
    const GtcrnStreamingPipelineConfiguration configuration_;

    // 48 kHz 장치 입력을 16 kHz GTCRN 입력으로 변환한다.
    StreamingResampler48To16 downsampler_;

    // 42/43개씩 들어오는 16 kHz sample을 256-sample hop까지 모은다.
    FixedAudioFifo<GtcrnStreamingPipeline::kInputFifoCapacity> inputFifo_;

    // 16 kHz waveform과 GTCRN spectrum 사이의 causal 변환 상태다.
    StreamingStft stft_;
    StreamingIstft istft_;

    // Stateful GTCRN ONNX 추론과 conv/tra/inter cache를 소유한다.
    GtcrnOnnxEnhancer enhancer_;

    // 16 kHz 처리 결과를 다시 48 kHz 장치 시간축으로 변환한다.
    StreamingResampler16To48 upsampler_;

    // 768 samples씩 생성되는 48 kHz 결과를 callback 크기로 나누어 보관한다.
    FixedAudioFifo<GtcrnStreamingPipeline::kOutputFifoCapacity> outputFifo_;

    // 한 callback의 downsampling 결과를 저장하는 사전 할당 고정 버퍼다.
    DownsampleBuffer downsampleBuffer_{};

    // FIFO에서 꺼낸 GTCRN 입력 hop과 ISTFT 출력 hop이다.
    StreamingAudioBlock modelInputBlock_{};
    StreamingAudioBlock modelOutputBlock_{};

    // Upsampler가 한 model hop에서 생성하는 768 samples를 저장한다.
    UpsampleBuffer upsampleBuffer_{};

    // 첫 model block 생성 전 callback에 제공할 silence sample 수다.
    const std::size_t startupSilenceSamples_;

    // callbackFrames/48000에 해당하는 deadline이다.
    const double callbackBudgetMilliseconds_;

    // Reset 이후 누적 카운터와 가장 최근 callback 단계별 시간이다.
    GtcrnStreamingPipelineStatistics statistics_{};
    GtcrnStreamingPipelineBlockTiming lastBlockTiming_{};

    // 한 번 false가 되면 reset까지 false를 유지하는 NaN/Inf 진단값이다.
    bool allFinite_ = true;
};

// 모델과 설정을 사용하여 내부 구현을 생성한다.
GtcrnStreamingPipeline::GtcrnStreamingPipeline(
    const std::filesystem::path& modelPath,
    GtcrnStreamingPipelineConfiguration configuration)
    : impl_(std::make_unique<Impl>(
          modelPath, std::move(configuration))) {}

GtcrnStreamingPipeline::~GtcrnStreamingPipeline() = default;

// 모든 스트리밍 상태와 통계를 새 스트림 기준으로 초기화한다.
void GtcrnStreamingPipeline::reset() noexcept { impl_->reset(); }

// ONNX Runtime을 지정 횟수만큼 워밍업한 뒤 파이프라인을 reset한다.
void GtcrnStreamingPipeline::warmUp(std::size_t iterations) {
    impl_->warmUp(iterations);
}

// 48 kHz mono 입력 block 하나를 전체 동기식 경로로 처리한다.
void GtcrnStreamingPipeline::processBlock(
    const float* input48k,
    float* output48k,
    std::size_t frameCount) {
    impl_->processBlock(input48k, output48k, frameCount);
}

// 생성 시 고정된 설정을 반환한다.
const GtcrnStreamingPipelineConfiguration&
GtcrnStreamingPipeline::configuration() const noexcept {
    return impl_->configuration();
}

// Reset 이후 누적된 처리 및 FIFO 통계를 반환한다.
const GtcrnStreamingPipelineStatistics&
GtcrnStreamingPipeline::statistics() const noexcept {
    return impl_->statistics();
}

// 가장 최근 callback의 단계별 처리시간을 반환한다.
const GtcrnStreamingPipelineBlockTiming&
GtcrnStreamingPipeline::lastBlockTiming() const noexcept {
    return impl_->lastBlockTiming();
}

// 현재 16 kHz 입력 FIFO에 대기 중인 sample 수를 반환한다.
std::size_t GtcrnStreamingPipeline::inputFifoSamples() const noexcept {
    return impl_->inputFifoSamples();
}

// 현재 48 kHz 출력 FIFO에 대기 중인 sample 수를 반환한다.
std::size_t GtcrnStreamingPipeline::outputFifoSamples() const noexcept {
    return impl_->outputFifoSamples();
}

// 스트림 시작 시 출력 FIFO에 미리 넣은 silence sample 수를 반환한다.
std::size_t GtcrnStreamingPipeline::startupSilenceSamples() const noexcept {
    return impl_->startupSilenceSamples();
}

// 설정된 callback block이 표현하는 실제 시간 길이를 ms로 반환한다.
double GtcrnStreamingPipeline::callbackBudgetMilliseconds() const noexcept {
    return impl_->callbackBudgetMilliseconds();
}

// 출력 및 모든 DSP 상태의 NaN/Inf 여부를 검사한다.
bool GtcrnStreamingPipeline::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

}  // namespace voice
