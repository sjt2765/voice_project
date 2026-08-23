#include "audio/streaming_stft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <utility>

namespace voice {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr float kNormalizationEpsilon = 1.0e-8F;

static_assert(
    StreamingStftFormat::kFftSize ==
        StreamingStftFormat::kHopSize * 2,
    "The current overlap-add implementation requires 50 percent overlap");
static_assert(
    (StreamingStftFormat::kFftSize &
     (StreamingStftFormat::kFftSize - 1)) == 0,
    "The radix-2 FFT size must be a power of two");

using Complex = std::complex<double>;
using ComplexFftBuffer =
    std::array<Complex, StreamingStftFormat::kFftSize>;
using Window = std::array<float, StreamingStftFormat::kWindowSize>;
using WindowPower = std::array<float, StreamingStftFormat::kWindowSize>;

// torch.hann_window(512, periodic=true).pow(0.5)와 같은 정의를 사용한다.
// Hann 값을 먼저 float로 반올림한 뒤 sqrt를 계산해 Python float32 window와의
// 차이를 줄인다.
Window buildPeriodicSquareRootHann() noexcept {
    Window window{};
    for (std::size_t index = 0; index < window.size(); ++index) {
        const double phase =
            2.0 * kPi * static_cast<double>(index) /
            static_cast<double>(window.size());
        const float hann = static_cast<float>(
            0.5 - 0.5 * std::cos(phase));
        window[index] = std::sqrt(std::max(hann, 0.0F));
    }
    return window;
}

WindowPower buildWindowPower(const Window& window) noexcept {
    WindowPower power{};
    for (std::size_t index = 0; index < window.size(); ++index) {
        power[index] = window[index] * window[index];
    }
    return power;
}

// 고정 크기 radix-2 FFT다. twiddle factor와 작업 메모리는 생성 시 준비되며
// transform 호출 중에는 메모리를 할당하지 않는다.
class Radix2Fft512 {
public:
    Radix2Fft512() noexcept {
        for (std::size_t index = 0; index < forwardTwiddles_.size(); ++index) {
            const double angle =
                -2.0 * kPi * static_cast<double>(index) /
                static_cast<double>(StreamingStftFormat::kFftSize);
            forwardTwiddles_[index] = Complex(
                std::cos(angle), std::sin(angle));
        }
    }

    void forward(ComplexFftBuffer& values) const noexcept {
        transform(values, false);
    }

    void inverse(ComplexFftBuffer& values) const noexcept {
        transform(values, true);
    }

private:
    void transform(ComplexFftBuffer& values, bool inverse) const noexcept {
        constexpr std::size_t fftSize = StreamingStftFormat::kFftSize;

        // Iterative Cooley-Tukey가 요구하는 bit-reversed 입력 순서로 바꾼다.
        std::size_t reversed = 0;
        for (std::size_t index = 1; index < fftSize; ++index) {
            std::size_t bit = fftSize >> 1;
            while ((reversed & bit) != 0) {
                reversed ^= bit;
                bit >>= 1;
            }
            reversed ^= bit;
            if (index < reversed) {
                std::swap(values[index], values[reversed]);
            }
        }

        for (std::size_t length = 2; length <= fftSize; length <<= 1) {
            const std::size_t halfLength = length >> 1;
            const std::size_t twiddleStep = fftSize / length;

            for (std::size_t block = 0; block < fftSize; block += length) {
                for (std::size_t offset = 0;
                     offset < halfLength;
                     ++offset) {
                    Complex twiddle =
                        forwardTwiddles_[offset * twiddleStep];
                    if (inverse) {
                        twiddle = std::conj(twiddle);
                    }

                    const Complex even = values[block + offset];
                    const Complex odd =
                        values[block + offset + halfLength] * twiddle;
                    values[block + offset] = even + odd;
                    values[block + offset + halfLength] = even - odd;
                }
            }
        }

        if (inverse) {
            const double scale = 1.0 / static_cast<double>(fftSize);
            for (Complex& value : values) {
                value *= scale;
            }
        }
    }

    std::array<Complex, StreamingStftFormat::kFftSize / 2>
        forwardTwiddles_{};
};

template <typename T, std::size_t N>
bool allFinite(const std::array<T, N>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](const T& value) {
        return std::isfinite(value);
    });
}

template <std::size_t N>
bool allFinite(const std::array<Complex, N>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](const Complex& value) {
        return std::isfinite(value.real()) && std::isfinite(value.imag());
    });
}

void normalizeHead(
    const StreamingAudioBlock& signalHead,
    const StreamingAudioBlock& weightHead,
    StreamingAudioBlock& output) noexcept {
    for (std::size_t index = 0; index < output.size(); ++index) {
        const float denominator =
            std::max(weightHead[index], kNormalizationEpsilon);
        output[index] = signalHead[index] / denominator;
    }
}

template <typename T, std::size_t N>
void shiftLeftByHop(std::array<T, N>& buffer) noexcept {
    constexpr std::size_t hopSize = StreamingStftFormat::kHopSize;
    static_assert(N >= hopSize, "The overlap buffer is smaller than one hop");

    for (std::size_t index = 0; index < N - hopSize; ++index) {
        buffer[index] = buffer[index + hopSize];
    }
    std::fill(buffer.end() - hopSize, buffer.end(), T{});
}

}  // namespace

class StreamingStft::Impl {
public:
    Impl() noexcept : window_(buildPeriodicSquareRootHann()) {}

    void reset() noexcept {
        inputBuffer_.fill(0.0F);
        spectrumFrame_.fill(0.0F);
        fftBuffer_.fill(Complex{});
        processedFrames_ = 0;
    }

    const StreamingSpectrumFrame& processBlock(
        const StreamingAudioBlock& inputBlock) noexcept {
        constexpr std::size_t hopSize = StreamingStftFormat::kHopSize;

        // [old 256 | new 256]을 유지한다. 첫 호출에서는 old 영역이 reset에서
        // 만든 0이므로 causal left padding 한 hop이 자동으로 적용된다.
        for (std::size_t index = 0; index < hopSize; ++index) {
            inputBuffer_[index] = inputBuffer_[index + hopSize];
            inputBuffer_[index + hopSize] = inputBlock[index];
        }

        // Python은 float32 파형과 float32 window를 먼저 곱한 뒤 RFFT를 한다.
        // 같은 반올림 순서를 유지한 값을 double FFT 작업 버퍼에 넣는다.
        for (std::size_t index = 0; index < fftBuffer_.size(); ++index) {
            const float windowed = inputBuffer_[index] * window_[index];
            fftBuffer_[index] = Complex(static_cast<double>(windowed), 0.0);
        }
        fft_.forward(fftBuffer_);

        for (std::size_t bin = 0;
             bin < StreamingStftFormat::kFrequencyBins;
             ++bin) {
            spectrumFrame_[bin * 2] =
                static_cast<float>(fftBuffer_[bin].real());
            spectrumFrame_[bin * 2 + 1] =
                static_cast<float>(fftBuffer_[bin].imag());
        }

        ++processedFrames_;
        return spectrumFrame_;
    }

    std::size_t processedFrames() const noexcept { return processedFrames_; }

    bool stateIsFinite() const noexcept {
        return allFinite(window_) && allFinite(inputBuffer_) &&
               allFinite(spectrumFrame_) && allFinite(fftBuffer_);
    }

private:
    const Window window_;
    Radix2Fft512 fft_;
    std::array<float, StreamingStftFormat::kWindowSize> inputBuffer_{};
    ComplexFftBuffer fftBuffer_{};
    StreamingSpectrumFrame spectrumFrame_{};
    std::size_t processedFrames_ = 0;
};

class StreamingIstft::Impl {
public:
    Impl() noexcept
        : window_(buildPeriodicSquareRootHann()),
          windowPower_(buildWindowPower(window_)) {}

    void reset() noexcept {
        outputSignal_.fill(0.0F);
        outputWeight_.fill(0.0F);
        fftBuffer_.fill(Complex{});
        processedFrames_ = 0;
    }

    bool processFrame(
        const StreamingSpectrumFrame& spectrumFrame,
        StreamingAudioBlock& outputBlock) noexcept {
        constexpr std::size_t fftSize = StreamingStftFormat::kFftSize;
        constexpr std::size_t bins = StreamingStftFormat::kFrequencyBins;
        constexpr std::size_t hopSize = StreamingStftFormat::kHopSize;

        // rFFT의 0..Nyquist bin을 복원한다.
        for (std::size_t bin = 0; bin < bins; ++bin) {
            fftBuffer_[bin] = Complex(
                static_cast<double>(spectrumFrame[bin * 2]),
                static_cast<double>(spectrumFrame[bin * 2 + 1]));
        }

        // 실수 파형의 음수 주파수는 양수 주파수의 켤레 대칭이다.
        // DC(0)와 Nyquist(256)는 한 번만 존재하므로 1..255만 복사한다.
        for (std::size_t bin = bins; bin < fftSize; ++bin) {
            fftBuffer_[bin] = std::conj(fftBuffer_[fftSize - bin]);
        }

        fft_.inverse(fftBuffer_);

        // NumPy irfft 결과를 먼저 float32로 변환한 뒤 synthesis window를
        // 곱하는 Python 기준선의 반올림 순서를 그대로 따른다.
        for (std::size_t index = 0; index < fftSize; ++index) {
            const float timeSample =
                static_cast<float>(fftBuffer_[index].real());
            const float synthesisSample = timeSample * window_[index];
            outputSignal_[index] += synthesisSample;
            outputWeight_[index] += windowPower_[index];
        }

        StreamingAudioBlock signalHead{};
        StreamingAudioBlock weightHead{};
        std::copy_n(outputSignal_.begin(), hopSize, signalHead.begin());
        std::copy_n(outputWeight_.begin(), hopSize, weightHead.begin());
        normalizeHead(signalHead, weightHead, outputBlock);

        shiftLeftByHop(outputSignal_);
        shiftLeftByHop(outputWeight_);

        const bool outputIsValid = processedFrames_ != 0;
        ++processedFrames_;
        if (!outputIsValid) {
            // 첫 head는 실제 음성이 아니라 시작 zero padding 구간이다.
            outputBlock.fill(0.0F);
        }
        return outputIsValid;
    }

    bool flushTail(StreamingAudioBlock& outputBlock) const noexcept {
        if (processedFrames_ == 0) {
            outputBlock.fill(0.0F);
            return false;
        }

        StreamingAudioBlock signalHead{};
        StreamingAudioBlock weightHead{};
        std::copy_n(
            outputSignal_.begin(), StreamingStftFormat::kHopSize,
            signalHead.begin());
        std::copy_n(
            outputWeight_.begin(), StreamingStftFormat::kHopSize,
            weightHead.begin());
        normalizeHead(signalHead, weightHead, outputBlock);
        return true;
    }

    std::size_t processedFrames() const noexcept { return processedFrames_; }

    bool stateIsFinite() const noexcept {
        return allFinite(window_) && allFinite(windowPower_) &&
               allFinite(outputSignal_) && allFinite(outputWeight_) &&
               allFinite(fftBuffer_);
    }

private:
    const Window window_;
    const WindowPower windowPower_;
    Radix2Fft512 fft_;
    std::array<float, StreamingStftFormat::kWindowSize> outputSignal_{};
    std::array<float, StreamingStftFormat::kWindowSize> outputWeight_{};
    ComplexFftBuffer fftBuffer_{};
    std::size_t processedFrames_ = 0;
};

StreamingStft::StreamingStft() : impl_(std::make_unique<Impl>()) {
    impl_->reset();
}

StreamingStft::~StreamingStft() = default;
StreamingStft::StreamingStft(StreamingStft&&) noexcept = default;
StreamingStft& StreamingStft::operator=(StreamingStft&&) noexcept = default;

void StreamingStft::reset() noexcept { impl_->reset(); }

const StreamingSpectrumFrame& StreamingStft::processBlock(
    const StreamingAudioBlock& inputBlock) noexcept {
    return impl_->processBlock(inputBlock);
}

std::size_t StreamingStft::processedFrames() const noexcept {
    return impl_->processedFrames();
}

bool StreamingStft::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

StreamingIstft::StreamingIstft() : impl_(std::make_unique<Impl>()) {
    impl_->reset();
}

StreamingIstft::~StreamingIstft() = default;
StreamingIstft::StreamingIstft(StreamingIstft&&) noexcept = default;
StreamingIstft& StreamingIstft::operator=(StreamingIstft&&) noexcept = default;

void StreamingIstft::reset() noexcept { impl_->reset(); }

bool StreamingIstft::processFrame(
    const StreamingSpectrumFrame& spectrumFrame,
    StreamingAudioBlock& outputBlock) noexcept {
    return impl_->processFrame(spectrumFrame, outputBlock);
}

bool StreamingIstft::flushTail(
    StreamingAudioBlock& outputBlock) const noexcept {
    return impl_->flushTail(outputBlock);
}

std::size_t StreamingIstft::processedFrames() const noexcept {
    return impl_->processedFrames();
}

bool StreamingIstft::stateIsFinite() const noexcept {
    return impl_->stateIsFinite();
}

}  // namespace voice
