#include "audio/rnnoise_enhancer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace voice {

RnnoiseEnhancer::RnnoiseEnhancer()
    : frameSize_(rnnoise_get_frame_size())
{
    if (frameSize_ != kExpectedFrameSize) {
        throw std::runtime_error("Unsupported RNNoise frame size: " +
                                 std::to_string(frameSize_));
    }

    // nullptr는 RNNoise에 내장된 공식 기본 모델을 사용한다는 뜻이다.
    state_ = rnnoise_create(nullptr);
    if (state_ == nullptr) {
        throw std::runtime_error("Failed to create RNNoise state");
    }
}

RnnoiseEnhancer::~RnnoiseEnhancer() {
    if (state_ != nullptr) {
        rnnoise_destroy(state_);
    }
}

float RnnoiseEnhancer::processFrame(const float* input, float* output) noexcept {
    if (state_ == nullptr || input == nullptr || output == nullptr) {
        return 0.0f;
    }

    // RNNoise 공식 모델은 float 배열을 사용하지만 PCM16 크기 범위로 학습되었다.
    for (int i = 0; i < frameSize_; ++i) {
        const float safeInput = std::isfinite(input[i]) ? input[i] : 0.0f;
        scaledInput_[i] = std::clamp(safeInput, -1.0f, 1.0f) * kPcm16Scale;
    }

    const float vadProbability =
        rnnoise_process_frame(state_, scaledOutput_.data(), scaledInput_.data());

    for (int i = 0; i < frameSize_; ++i) {
        const float normalized = scaledOutput_[i] / kPcm16Scale;
        output[i] = std::isfinite(normalized)
            ? std::clamp(normalized, -1.0f, 1.0f)
            : 0.0f;
    }

    return vadProbability;
}

} // namespace voice
