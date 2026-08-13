#include "audio/rnnoise_enhancer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

int processRawFile(const std::string& inputPath, const std::string& outputPath) {
    std::ifstream inputFile(inputPath, std::ios::binary);
    std::ofstream outputFile(outputPath, std::ios::binary);
    if (!inputFile || !outputFile) {
        std::cerr << "Failed to open RAW input or output file." << std::endl;
        return 1;
    }

    voice::RnnoiseEnhancer enhancer;
    std::array<std::int16_t, voice::RnnoiseEnhancer::kExpectedFrameSize> pcmInput{};
    std::array<float, voice::RnnoiseEnhancer::kExpectedFrameSize> input{};
    std::array<float, voice::RnnoiseEnhancer::kExpectedFrameSize> output{};

    std::uint64_t processedFrames = 0;
    while (inputFile.read(reinterpret_cast<char*>(pcmInput.data()),
                          static_cast<std::streamsize>(pcmInput.size() * sizeof(std::int16_t)))) {
        for (std::size_t i = 0; i < pcmInput.size(); ++i) {
            input[i] = voice::audio::pcm16ToFloat(pcmInput[i]);
        }

        enhancer.processFrame(input.data(), output.data());

        for (std::size_t i = 0; i < output.size(); ++i) {
            pcmInput[i] = voice::audio::floatToPcm16(output[i]);
        }
        outputFile.write(reinterpret_cast<const char*>(pcmInput.data()),
                         static_cast<std::streamsize>(pcmInput.size() * sizeof(std::int16_t)));
        ++processedFrames;
    }

    std::cout << "Processed RAW frames: " << processedFrames << std::endl;
    return processedFrames > 0 ? 0 : 1;
}

int runSyntheticTest() {
    voice::RnnoiseEnhancer enhancer;
    constexpr int kTestSeconds = 2;
    constexpr int kFrameCount =
        kTestSeconds * voice::RnnoiseEnhancer::kSampleRate /
        voice::RnnoiseEnhancer::kExpectedFrameSize;

    std::array<float, voice::RnnoiseEnhancer::kExpectedFrameSize> input{};
    std::array<float, voice::RnnoiseEnhancer::kExpectedFrameSize> output{};
    std::vector<double> timingsMicroseconds;
    timingsMicroseconds.reserve(kFrameCount);

    std::uint32_t noiseState = 0x12345678u;
    double inputEnergy = 0.0;
    double outputEnergy = 0.0;
    double vadSum = 0.0;
    bool finiteOutput = true;

    for (int frame = 0; frame < kFrameCount; ++frame) {
        for (int i = 0; i < enhancer.frameSize(); ++i) {
            const std::uint64_t sampleIndex =
                static_cast<std::uint64_t>(frame) * enhancer.frameSize() + i;
            const double time = static_cast<double>(sampleIndex) /
                                voice::RnnoiseEnhancer::kSampleRate;

            noiseState = 1664525u * noiseState + 1013904223u;
            const float noise =
                (static_cast<float>((noiseState >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * 0.08f;
            const float speechLikeTone =
                0.18f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * time)) +
                0.08f * static_cast<float>(std::sin(2.0 * kPi * 440.0 * time));
            input[i] = speechLikeTone + noise;
            inputEnergy += static_cast<double>(input[i]) * input[i];
        }

        const auto start = std::chrono::steady_clock::now();
        const float vad = enhancer.processFrame(input.data(), output.data());
        const auto end = std::chrono::steady_clock::now();

        timingsMicroseconds.push_back(
            std::chrono::duration<double, std::micro>(end - start).count());
        vadSum += vad;

        for (float sample : output) {
            finiteOutput = finiteOutput && std::isfinite(sample);
            outputEnergy += static_cast<double>(sample) * sample;
        }
    }

    std::sort(timingsMicroseconds.begin(), timingsMicroseconds.end());
    const auto percentile = [&](double fraction) {
        const std::size_t index = static_cast<std::size_t>(
            fraction * static_cast<double>(timingsMicroseconds.size() - 1));
        return timingsMicroseconds[index];
    };

    const double sampleCount = static_cast<double>(
        kFrameCount * voice::RnnoiseEnhancer::kExpectedFrameSize);
    const double inputRms = std::sqrt(inputEnergy / sampleCount);
    const double outputRms = std::sqrt(outputEnergy / sampleCount);

    std::cout << "RNNoise frame size: " << enhancer.frameSize() << " samples" << std::endl;
    std::cout << "Synthetic frames: " << kFrameCount << std::endl;
    std::cout << "Input RMS: " << inputRms << std::endl;
    std::cout << "Output RMS: " << outputRms << std::endl;
    std::cout << "Average VAD probability: " << vadSum / kFrameCount << std::endl;
    std::cout << "Inference P50: " << percentile(0.50) << " us" << std::endl;
    std::cout << "Inference P95: " << percentile(0.95) << " us" << std::endl;
    std::cout << "Inference P99: " << percentile(0.99) << " us" << std::endl;
    std::cout << "Inference max: " << timingsMicroseconds.back() << " us" << std::endl;

    if (!finiteOutput || outputEnergy <= std::numeric_limits<double>::epsilon()) {
        std::cerr << "RNNoise synthetic validation failed." << std::endl;
        return 1;
    }

    std::cout << "RNNoise synthetic validation passed." << std::endl;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            return runSyntheticTest();
        }

        if (argc == 3) {
            std::cout << "Input format: 48kHz mono signed 16-bit little-endian RAW" << std::endl;
            return processRawFile(argv[1], argv[2]);
        }

        std::cerr << "Usage:\n"
                  << "  rnnoise_offline_test\n"
                  << "  rnnoise_offline_test <input.raw> <output.raw>" << std::endl;
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "RNNoise error: " << exception.what() << std::endl;
        return 1;
    }
}
