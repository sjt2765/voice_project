#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace voice::audio {

// 프로젝트 전체에서 사용하는 공통 시간축이다. RNNoise 기본 모델도 48kHz를 요구한다.
inline constexpr int kSampleRate = 48000;

// 장치 전송 형식은 Windows 장치 설정과 맞춘 16-bit PCM을 사용한다.
// 채널 수는 WASAPI 장치가 지원하면 2채널을 우선하고, 모노 장치는 1채널로 연다.
inline constexpr int kPreferredInputChannels = 2;
inline constexpr int kPreferredOutputChannels = 2;
inline constexpr int kBitsPerSample = 16;

// RNNoise 내부 처리는 장치 채널 수와 관계없이 48kHz 모노 float(-1~1)로 고정한다.
inline constexpr int kProcessingChannels = 1;
inline constexpr int kRnnoiseFrameSize = 480;
inline constexpr unsigned long kMaxRealtimeCallbackFrames = 480;

inline int preferredDeviceChannels(int maximumChannels) noexcept {
    return maximumChannels >= 2 ? 2 : (maximumChannels >= 1 ? 1 : 0);
}

inline float pcm16ToFloat(std::int16_t sample) noexcept {
    return static_cast<float>(sample) / 32768.0f;
}

inline std::int16_t floatToPcm16(float sample) noexcept {
    const float finiteSample = std::isfinite(sample) ? sample : 0.0f;
    const float clamped = std::clamp(finiteSample, -1.0f, 1.0f);
    return static_cast<std::int16_t>(std::lround(clamped * 32767.0f));
}

// interleaved PCM16 장치 입력의 모든 채널을 평균하여 RNNoise용 모노 샘플로 만든다.
inline float readMonoPcm16(const std::int16_t* interleavedInput,
                           unsigned long frameIndex,
                           int channelCount) noexcept
{
    if (interleavedInput == nullptr || channelCount <= 0) {
        return 0.0f;
    }

    std::int32_t sum = 0;
    const auto base = static_cast<std::size_t>(frameIndex) *
                      static_cast<std::size_t>(channelCount);
    for (int channel = 0; channel < channelCount; ++channel) {
        sum += interleavedInput[base + static_cast<std::size_t>(channel)];
    }

    return static_cast<float>(sum) /
           (32768.0f * static_cast<float>(channelCount));
}

// 모노 처리 결과를 장치의 모든 출력 채널에 동일하게 복제한다.
inline void writeMonoPcm16(std::int16_t* interleavedOutput,
                           unsigned long frameIndex,
                           int channelCount,
                           float monoSample) noexcept
{
    if (interleavedOutput == nullptr || channelCount <= 0) {
        return;
    }

    const std::int16_t pcmSample = floatToPcm16(monoSample);
    const auto base = static_cast<std::size_t>(frameIndex) *
                      static_cast<std::size_t>(channelCount);
    for (int channel = 0; channel < channelCount; ++channel) {
        interleavedOutput[base + static_cast<std::size_t>(channel)] = pcmSample;
    }
}

} // namespace voice::audio
