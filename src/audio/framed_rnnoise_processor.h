#pragma once

#include "audio/fixed_audio_fifo.h"
#include "audio/rnnoise_enhancer.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include <portaudio.h>

namespace voice {

enum class ProcessingMode {
    RawBypass,
    FramedBypass,
    Rnnoise
};

const char* processingModeName(ProcessingMode mode) noexcept;

struct RealtimeStatistics {
    static constexpr std::size_t kMaxTimingSamples = 12000;

    std::uint64_t callbackCount = 0;
    std::uint64_t sampleCount = 0;
    std::uint64_t processedFrameCount = 0;
    std::uint64_t inputOverflowCount = 0;
    std::uint64_t inputUnderflowCount = 0;
    std::uint64_t outputOverflowCount = 0;
    std::uint64_t outputUnderflowCount = 0;
    std::uint64_t primingOutputCount = 0;
    std::uint64_t fifoOverflowCount = 0;
    std::uint64_t fifoUnderflowCount = 0;
    double vadSum = 0.0;
    std::array<double, kMaxTimingSamples> processingMicroseconds{};
    std::size_t timingCount = 0;
};

class FramedRnnoiseProcessor {
public:
    static constexpr std::size_t kFrameSize =
        RnnoiseEnhancer::kExpectedFrameSize;
    static constexpr std::size_t kOutputFifoCapacity = kFrameSize * 4;

    explicit FramedRnnoiseProcessor(ProcessingMode mode);

    void process(const float* input,
                 float* output,
                 unsigned long framesPerBuffer,
                 PaStreamCallbackFlags statusFlags) noexcept;

    // WASAPI 장치의 interleaved 16-bit PCM을 내부 모노 float 처리 형식으로 변환한다.
    // 입력이 스테레오이면 평균하여 모노로 만들고, 처리 결과는 모든 출력 채널에 복제한다.
    void processPcm16(const std::int16_t* interleavedInput,
                      int inputChannels,
                      std::int16_t* interleavedOutput,
                      int outputChannels,
                      unsigned long framesPerBuffer,
                      PaStreamCallbackFlags statusFlags) noexcept;

    ProcessingMode mode() const noexcept { return mode_; }
    const RealtimeStatistics& statistics() const noexcept { return statistics_; }

private:
    void processCompletedFrame() noexcept;

    ProcessingMode mode_;
    RnnoiseEnhancer enhancer_;
    std::array<float, kFrameSize> inputFrame_{};
    std::array<float, kFrameSize> processedFrame_{};
    std::size_t inputFrameCount_ = 0;
    FixedAudioFifo<kOutputFifoCapacity> outputFifo_;
    std::array<float, audio::kMaxRealtimeCallbackFrames> deviceInputMono_{};
    std::array<float, audio::kMaxRealtimeCallbackFrames> deviceOutputMono_{};
    RealtimeStatistics statistics_;
};

} // namespace voice
