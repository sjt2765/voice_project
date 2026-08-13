#pragma once

#include "audio/audio_format.h"

#include <array>

#include <rnnoise.h>

namespace voice {

class RnnoiseEnhancer {
public:
    static constexpr int kSampleRate = audio::kSampleRate;
    static constexpr int kExpectedFrameSize = audio::kRnnoiseFrameSize;

    RnnoiseEnhancer();
    ~RnnoiseEnhancer();

    RnnoiseEnhancer(const RnnoiseEnhancer&) = delete;
    RnnoiseEnhancer& operator=(const RnnoiseEnhancer&) = delete;

    int frameSize() const noexcept { return frameSize_; }

    // 정규화된 모노 float 범위(-1~1)의 한 프레임을 처리한다.
    // 반환값은 RNNoise가 계산한 음성 존재 확률(VAD probability)이다.
    float processFrame(const float* input, float* output) noexcept;

private:
    static constexpr float kPcm16Scale = 32768.0f;

    DenoiseState* state_ = nullptr;
    int frameSize_ = 0;
    std::array<float, kExpectedFrameSize> scaledInput_{};
    std::array<float, kExpectedFrameSize> scaledOutput_{};
};

} // namespace voice
