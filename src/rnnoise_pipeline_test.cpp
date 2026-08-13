#include "audio/framed_rnnoise_processor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr std::size_t kTestSamples = 48000;

bool runModeTest(voice::ProcessingMode mode, std::size_t callbackFrames) {
    voice::FramedRnnoiseProcessor processor(mode);
    std::vector<float> input(kTestSamples);
    std::vector<float> output(kTestSamples, 0.0f);

    for (std::size_t i = 0; i < input.size(); ++i) {
        const double time = static_cast<double>(i) /
                            voice::RnnoiseEnhancer::kSampleRate;
        input[i] = 0.2f * static_cast<float>(
            std::sin(2.0 * 3.14159265358979323846 * 300.0 * time));
    }

    for (std::size_t offset = 0; offset < input.size(); offset += callbackFrames) {
        const std::size_t count = std::min(callbackFrames, input.size() - offset);
        processor.process(input.data() + offset,
                          output.data() + offset,
                          static_cast<unsigned long>(count),
                          0);
    }

    const auto& statistics = processor.statistics();
    bool passed = statistics.fifoOverflowCount == 0 &&
                  statistics.fifoUnderflowCount == 0;

    for (float sample : output) {
        passed = passed && std::isfinite(sample);
    }

    if (mode == voice::ProcessingMode::RawBypass) {
        for (std::size_t i = 0; i < input.size(); ++i) {
            passed = passed && input[i] == output[i];
        }
    } else if (mode == voice::ProcessingMode::FramedBypass) {
        constexpr std::size_t delay = voice::FramedRnnoiseProcessor::kFrameSize;
        for (std::size_t i = 0; i < output.size(); ++i) {
            const float expected = i < delay ? 0.0f : input[i - delay];
            passed = passed && expected == output[i];
        }
    }

    std::cout << "Mode=" << voice::processingModeName(mode)
              << ", callbackFrames=" << callbackFrames
              << ", processedFrames=" << statistics.processedFrameCount
              << ", fifoOverflow=" << statistics.fifoOverflowCount
              << ", fifoUnderflow=" << statistics.fifoUnderflowCount
              << ": " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed;
}

bool runPcm16StereoAdapterTest(voice::ProcessingMode mode,
                               std::size_t callbackFrames)
{
    constexpr int kChannels = 2;
    voice::FramedRnnoiseProcessor processor(mode);
    std::vector<std::int16_t> input(kTestSamples * kChannels);
    std::vector<std::int16_t> output(kTestSamples * kChannels, 0);

    // 좌우 채널의 크기를 다르게 만들어 실제 downmix 평균과 mono-to-stereo 복제를 검증한다.
    for (std::size_t frame = 0; frame < kTestSamples; ++frame) {
        const double time = static_cast<double>(frame) /
                            voice::audio::kSampleRate;
        const float tone = static_cast<float>(
            std::sin(2.0 * 3.14159265358979323846 * 300.0 * time));
        input[frame * kChannels] = voice::audio::floatToPcm16(0.20f * tone);
        input[frame * kChannels + 1] = voice::audio::floatToPcm16(0.10f * tone);
    }

    for (std::size_t offset = 0; offset < kTestSamples; offset += callbackFrames) {
        const std::size_t count = std::min(callbackFrames, kTestSamples - offset);
        processor.processPcm16(
            input.data() + offset * kChannels,
            kChannels,
            output.data() + offset * kChannels,
            kChannels,
            static_cast<unsigned long>(count),
            0);
    }

    const auto& statistics = processor.statistics();
    bool passed = statistics.fifoOverflowCount == 0 &&
                  statistics.fifoUnderflowCount == 0;

    // 출력은 RNNoise 내부 모노 처리 결과를 양쪽 채널에 복제하므로 항상 L == R이어야 한다.
    for (std::size_t frame = 0; frame < kTestSamples; ++frame) {
        passed = passed &&
                 output[frame * kChannels] == output[frame * kChannels + 1];
    }

    if (mode == voice::ProcessingMode::RawBypass ||
        mode == voice::ProcessingMode::FramedBypass) {
        const std::size_t delay = mode == voice::ProcessingMode::RawBypass
            ? 0
            : voice::FramedRnnoiseProcessor::kFrameSize;
        for (std::size_t frame = 0; frame < kTestSamples; ++frame) {
            std::int16_t expected = 0;
            if (frame >= delay) {
                const float monoInput = voice::audio::readMonoPcm16(
                    input.data(),
                    static_cast<unsigned long>(frame - delay),
                    kChannels);
                expected = voice::audio::floatToPcm16(monoInput);
            }
            passed = passed && output[frame * kChannels] == expected;
        }
    }

    std::cout << "PCM16Stereo mode=" << voice::processingModeName(mode)
              << ", callbackFrames=" << callbackFrames
              << ", processedFrames=" << statistics.processedFrameCount
              << ", fifoOverflow=" << statistics.fifoOverflowCount
              << ", fifoUnderflow=" << statistics.fifoUnderflowCount
              << ": " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed;
}

} // namespace

int main() {
    bool passed = true;
    for (std::size_t callbackFrames : {std::size_t{480}, std::size_t{128}}) {
        passed = runModeTest(voice::ProcessingMode::RawBypass, callbackFrames) && passed;
        passed = runModeTest(voice::ProcessingMode::FramedBypass, callbackFrames) && passed;
        passed = runModeTest(voice::ProcessingMode::Rnnoise, callbackFrames) && passed;
        passed = runPcm16StereoAdapterTest(
                     voice::ProcessingMode::RawBypass, callbackFrames) && passed;
        passed = runPcm16StereoAdapterTest(
                     voice::ProcessingMode::FramedBypass, callbackFrames) && passed;
        passed = runPcm16StereoAdapterTest(
                     voice::ProcessingMode::Rnnoise, callbackFrames) && passed;
    }
    return passed ? 0 : 1;
}
