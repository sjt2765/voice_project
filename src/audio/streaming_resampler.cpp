#include "audio/streaming_resampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace voice {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// 16 kHz로 내릴 때 새 Nyquist 주파수는 8 kHz다. 이보다 높은 성분이
// 0~8 kHz 대역으로 접혀 들어오는 aliasing을 줄이기 위해 8 kHz를 FIR의
// cutoff로 사용한다. Windowed-sinc FIR에서 cutoff는 transition band의
// 중심에 가까우므로 8 kHz에서 응답이 즉시 0이 되는 것은 아니다.
constexpr double kCutoffHz = 8000.0;

using FilterCoefficients =
    std::array<float, StreamingResamplerFormat::kFilterTaps>;
using DownsampleHistory =
    std::array<float, StreamingResamplerFormat::kFilterTaps>;

// Polyphase interpolation에서는 phase 하나가 3번째 계수만 사용한다.
// ceil(127 / 3) = 43개의 과거 16 kHz sample만 있으면 모든 phase를
// 계산할 수 있다.
constexpr std::size_t kInterpolationHistorySize =
    (StreamingResamplerFormat::kFilterTaps +
     StreamingResamplerFormat::kRateFactor - 1) /
    StreamingResamplerFormat::kRateFactor;
using UpsampleHistory = std::array<float, kInterpolationHistorySize>;

// sin(pi*x)/(pi*x). x=0은 극한값 1을 직접 반환한다.
double sinc(double value) noexcept {
    if (std::abs(value) < 1.0e-15) {
        return 1.0;
    }
    const double argument = kPi * value;
    return std::sin(argument) / argument;
}

// 127-tap Blackman-windowed sinc low-pass filter를 만든다.
//
// ideal low-pass impulse response:
//   h[n] = 2*fc*sinc(2*fc*(n-M))
//
// 여기서 fc는 48 kHz에 대해 정규화한 cutoff이고 M은 필터 중앙 index다.
// 유한 길이로 자를 때 생기는 ripple을 줄이기 위해 Blackman window를
// 곱한다. 마지막으로 계수 합을 1로 정규화하여 DC 신호의 크기를 보존한다.
// 이 함수는 객체 생성 시 한 번만 실행되고 process()에서는 호출되지 않는다.
FilterCoefficients buildLowPassFilter() noexcept {
    constexpr std::size_t taps = StreamingResamplerFormat::kFilterTaps;
    constexpr double center = static_cast<double>(taps - 1) / 2.0;
    constexpr double normalizedCutoff =
        kCutoffHz /
        static_cast<double>(StreamingResamplerFormat::kDeviceSampleRate);

    FilterCoefficients coefficients{};
    double coefficientSum = 0.0;

    for (std::size_t index = 0; index < taps; ++index) {
        const double position = static_cast<double>(index);
        const double centeredPosition = position - center;

        // Symmetric Blackman window. 양 끝은 0에 가까우며 잘린 sinc에서
        // 발생하는 side lobe를 낮춰 alias 성분을 억제한다.
        const double window =
            0.42 -
            0.50 * std::cos(2.0 * kPi * position /
                            static_cast<double>(taps - 1)) +
            0.08 * std::cos(4.0 * kPi * position /
                            static_cast<double>(taps - 1));

        const double idealLowPass =
            2.0 * normalizedCutoff *
            sinc(2.0 * normalizedCutoff * centeredPosition);
        const double coefficient = idealLowPass * window;

        coefficients[index] = static_cast<float>(coefficient);
        coefficientSum += coefficient;
    }

    // 부동소수점 및 window 적용으로 생긴 작은 DC gain 오차를 제거한다.
    for (float& coefficient : coefficients) {
        coefficient = static_cast<float>(
            static_cast<double>(coefficient) / coefficientSum);
    }
    return coefficients;
}

template <std::size_t N>
void pushHistory(
    std::array<float, N>& history,
    std::size_t& writeIndex,
    float sample) noexcept {
    // writeIndex는 다음 sample이 기록될 위치를 뜻한다. 기록 후 한 칸
    // 이동하므로, convolution 시 가장 최근 sample은 writeIndex 바로 앞이다.
    history[writeIndex] = sample;
    writeIndex = (writeIndex + 1) % N;
}

template <std::size_t N>
float historyAtDelay(
    const std::array<float, N>& history,
    std::size_t writeIndex,
    std::size_t delay) noexcept {
    // delay=0은 가장 최근 sample, delay=1은 그 직전 sample이다.
    const std::size_t newestIndex = (writeIndex + N - 1) % N;
    const std::size_t wrappedDelay = delay % N;
    return history[(newestIndex + N - wrappedDelay) % N];
}

template <std::size_t N>
bool allFinite(const std::array<float, N>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

}  // namespace

class StreamingResampler48To16::Impl {
public:
    Impl() noexcept : coefficients_(buildLowPassFilter()) { reset(); }

    void reset() noexcept {
        history_.fill(0.0F);
        historyWriteIndex_ = 0;

        // 첫 입력 sample의 시간 index는 0이다. 이후 0, 3, 6, ... 위치에서
        // 출력해야 FIR 중앙(63)과 decimation grid가 정확히 정렬된다.
        // 1은 "다음 입력 하나를 받으면 출력"이라는 뜻이다.
        inputSamplesUntilOutput_ = 1;

        processedInputSamples_ = 0;
        producedOutputSamples_ = 0;
    }

    std::size_t expectedOutputSamples(
        std::size_t inputCount) const noexcept {
        if (inputCount < inputSamplesUntilOutput_) {
            return 0;
        }

        // 첫 출력까지 필요한 입력을 제외한 뒤, 나머지에서 매 3 samples마다
        // 추가 출력이 하나 생긴다. 덧셈 기반 ceil 식을 피해서 size_t overflow
        // 가능성도 없앴다.
        return 1 +
               (inputCount - inputSamplesUntilOutput_) /
                   StreamingResamplerFormat::kRateFactor;
    }

    ResampleResult process(
        const float* input,
        std::size_t inputCount,
        float* output,
        std::size_t outputCapacity) noexcept {
        ResampleResult result{};
        if ((inputCount != 0 && input == nullptr) ||
            (outputCapacity != 0 && output == nullptr)) {
            return result;
        }

        while (result.inputConsumed < inputCount) {
            const bool nextInputProducesOutput =
                inputSamplesUntilOutput_ == 1;

            // 다음 입력을 history에 넣은 후 출력을 쓸 공간이 없다면 그 입력을
            // 아직 소비하지 않는다. 따라서 호출자가 나머지를 그대로 재시도할
            // 수 있고 phase와 history도 손상되지 않는다.
            if (nextInputProducesOutput &&
                result.outputProduced == outputCapacity) {
                break;
            }

            pushHistory(
                history_, historyWriteIndex_, input[result.inputConsumed]);
            ++result.inputConsumed;
            ++processedInputSamples_;
            --inputSamplesUntilOutput_;

            if (inputSamplesUntilOutput_ == 0) {
                output[result.outputProduced] = convolveCurrentSample();
                ++result.outputProduced;
                ++producedOutputSamples_;
                inputSamplesUntilOutput_ =
                    StreamingResamplerFormat::kRateFactor;
            }
        }
        return result;
    }

    std::uint64_t processedInputSamples() const noexcept {
        return processedInputSamples_;
    }

    std::uint64_t producedOutputSamples() const noexcept {
        return producedOutputSamples_;
    }

    bool stateIsFinite() const noexcept {
        return allFinite(coefficients_) && allFinite(history_);
    }

private:
    float convolveCurrentSample() const noexcept {
        // coefficients_[0]은 현재 입력, coefficients_[1]은 1 sample 과거와
        // 곱해지는 causal FIR convolution이다. double accumulator로 합산
        // 오차를 줄인 뒤 오디오 파이프라인 형식인 float로 반환한다.
        double sum = 0.0;
        for (std::size_t tap = 0; tap < coefficients_.size(); ++tap) {
            sum += static_cast<double>(coefficients_[tap]) *
                   static_cast<double>(
                       historyAtDelay(history_, historyWriteIndex_, tap));
        }
        return static_cast<float>(sum);
    }

    const FilterCoefficients coefficients_;

    // 최근 127개의 48 kHz 입력 sample을 원형 버퍼에 저장한다.
    DownsampleHistory history_{};
    std::size_t historyWriteIndex_ = 0;

    // 다음 16 kHz 출력이 생성될 때까지 필요한 48 kHz 입력 sample 수다.
    // 유효 범위는 1~3이다.
    std::size_t inputSamplesUntilOutput_ = 1;

    std::uint64_t processedInputSamples_ = 0;
    std::uint64_t producedOutputSamples_ = 0;
};

class StreamingResampler16To48::Impl {
public:
    Impl() noexcept : coefficients_(buildLowPassFilter()) { reset(); }

    void reset() noexcept {
        history_.fill(0.0F);
        historyWriteIndex_ = 0;
        processedInputSamples_ = 0;
        producedOutputSamples_ = 0;
    }

    ResampleResult process(
        const float* input,
        std::size_t inputCount,
        float* output,
        std::size_t outputCapacity) noexcept {
        ResampleResult result{};
        if ((inputCount != 0 && input == nullptr) ||
            (outputCapacity != 0 && output == nullptr)) {
            return result;
        }

        constexpr std::size_t rate =
            StreamingResamplerFormat::kRateFactor;

        while (result.inputConsumed < inputCount) {
            // 입력 하나는 항상 출력 세 개와 한 묶음이다. 세 칸이 모두 없으면
            // 입력을 소비하지 않아 다음 호출에서 정확히 이어갈 수 있게 한다.
            if (outputCapacity - result.outputProduced < rate) {
                break;
            }

            pushHistory(
                history_, historyWriteIndex_, input[result.inputConsumed]);
            ++result.inputConsumed;
            ++processedInputSamples_;

            for (std::size_t phase = 0; phase < rate; ++phase) {
                output[result.outputProduced] = convolvePhase(phase);
                ++result.outputProduced;
                ++producedOutputSamples_;
            }
        }
        return result;
    }

    std::uint64_t processedInputSamples() const noexcept {
        return processedInputSamples_;
    }

    std::uint64_t producedOutputSamples() const noexcept {
        return producedOutputSamples_;
    }

    bool stateIsFinite() const noexcept {
        return allFinite(coefficients_) && allFinite(history_);
    }

private:
    float convolvePhase(std::size_t phase) const noexcept {
        constexpr std::size_t rate =
            StreamingResamplerFormat::kRateFactor;

        // 개념적으로 16 kHz sample 사이에 0을 두 개 삽입한 뒤 48 kHz FIR을
        // 적용한 것과 같다. phase 0/1/2는 각각 coefficients_[phase],
        // coefficients_[phase+3], ...만 사용하므로 zero와의 불필요한 곱셈을
        // 하지 않는다.
        double sum = 0.0;
        std::size_t inputDelay = 0;
        for (std::size_t tap = phase;
             tap < coefficients_.size();
             tap += rate, ++inputDelay) {
            sum += static_cast<double>(coefficients_[tap]) *
                   static_cast<double>(historyAtDelay(
                       history_, historyWriteIndex_, inputDelay));
        }

        // Zero insertion은 sample 밀도를 1/3로 낮추므로 FIR 계수 합만 1이면
        // DC 크기도 1/3이 된다. 보간 비율 3을 곱해 원래 신호 크기를 복원한다.
        return static_cast<float>(sum * static_cast<double>(rate));
    }

    const FilterCoefficients coefficients_;
    UpsampleHistory history_{};
    std::size_t historyWriteIndex_ = 0;
    std::uint64_t processedInputSamples_ = 0;
    std::uint64_t producedOutputSamples_ = 0;
};

StreamingResampler48To16::StreamingResampler48To16()
    : impl_(std::make_unique<Impl>()) {}

StreamingResampler48To16::~StreamingResampler48To16() = default;
StreamingResampler48To16::StreamingResampler48To16(
    StreamingResampler48To16&&) noexcept = default;
StreamingResampler48To16& StreamingResampler48To16::operator=(
    StreamingResampler48To16&&) noexcept = default;

void StreamingResampler48To16::reset() noexcept { impl_->reset(); }

std::size_t StreamingResampler48To16::expectedOutputSamples(
    std::size_t inputCount) const noexcept {
    return impl_->expectedOutputSamples(inputCount);
}

ResampleResult StreamingResampler48To16::process(
    const float* input,
    std::size_t inputCount,
    float* output,
    std::size_t outputCapacity) noexcept {
    return impl_->process(input, inputCount, output, outputCapacity);
}

std::uint64_t StreamingResampler48To16::processedInputSamples()
    const noexcept {
    return impl_->processedInputSamples();
}

std::uint64_t StreamingResampler48To16::producedOutputSamples()
    const noexcept {
    return impl_->producedOutputSamples();
}

std::size_t StreamingResampler48To16::inputLatencySamples()
    const noexcept {
    return StreamingResamplerFormat::kFilterGroupDelayDeviceSamples;
}

std::size_t StreamingResampler48To16::outputLatencySamples()
    const noexcept {
    return StreamingResamplerFormat::kFilterGroupDelayModelSamples;
}

bool StreamingResampler48To16::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

StreamingResampler16To48::StreamingResampler16To48()
    : impl_(std::make_unique<Impl>()) {}

StreamingResampler16To48::~StreamingResampler16To48() = default;
StreamingResampler16To48::StreamingResampler16To48(
    StreamingResampler16To48&&) noexcept = default;
StreamingResampler16To48& StreamingResampler16To48::operator=(
    StreamingResampler16To48&&) noexcept = default;

void StreamingResampler16To48::reset() noexcept { impl_->reset(); }

std::size_t StreamingResampler16To48::expectedOutputSamples(
    std::size_t inputCount) noexcept {
    constexpr std::size_t rate =
        StreamingResamplerFormat::kRateFactor;
    if (inputCount > std::numeric_limits<std::size_t>::max() / rate) {
        return std::numeric_limits<std::size_t>::max();
    }
    return inputCount * rate;
}

ResampleResult StreamingResampler16To48::process(
    const float* input,
    std::size_t inputCount,
    float* output,
    std::size_t outputCapacity) noexcept {
    return impl_->process(input, inputCount, output, outputCapacity);
}

std::uint64_t StreamingResampler16To48::processedInputSamples()
    const noexcept {
    return impl_->processedInputSamples();
}

std::uint64_t StreamingResampler16To48::producedOutputSamples()
    const noexcept {
    return impl_->producedOutputSamples();
}

std::size_t StreamingResampler16To48::inputLatencySamples()
    const noexcept {
    return StreamingResamplerFormat::kFilterGroupDelayModelSamples;
}

std::size_t StreamingResampler16To48::outputLatencySamples()
    const noexcept {
    return StreamingResamplerFormat::kFilterGroupDelayDeviceSamples;
}

bool StreamingResampler16To48::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

}  // namespace voice
