#include "audio/streaming_resampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// 수치 검증의 기본 허용 범위다. FIR 구현을 바꾸었을 때 품질 변화가
// 자동으로 드러나게 하기 위해 코드 안에 명시적으로 기록한다.
constexpr double kBoundaryTolerance = 1.0e-7;
constexpr double kResetTolerance = 1.0e-7;
constexpr double kDcTolerance = 1.0e-4;
constexpr double kPassbandToleranceDb = 0.10;
constexpr double kMaximumStopbandDb = -60.0;
constexpr double kRoundTripRmsTolerance = 1.0e-3;
constexpr double kMaximumDeadlineMissRatio = 0.01;

struct Options {
    // 합성 파형 길이와 반복 횟수는 성능 측정량을 결정한다.
    std::size_t seconds = 2;
    std::size_t callbackFrames = 128;
    std::size_t warmupBlocks = 100;
    std::size_t repetitions = 10;
    std::filesystem::path dumpDirectory;
};

struct ErrorSummary {
    double maxAbsolute = 0.0;
    double meanAbsolute = 0.0;
    double rms = 0.0;
};

struct TimingSummary {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double maximum = 0.0;
};

struct PerformanceResult {
    std::vector<double> downsampleMilliseconds;
    std::vector<double> upsampleMilliseconds;
    std::vector<double> totalMilliseconds;
    std::size_t deadlineMisses = 0;
    std::size_t measuredCallbacks = 0;
    bool allSamplesConsumed = true;
    bool stateFinite = true;
};

std::size_t parsePositiveSize(const std::string& text, const char* option) {
    if (!text.empty() && text.front() == '-') {
        throw std::invalid_argument(
            std::string(option) + " must be a positive integer");
    }

    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0 ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            std::string(option) + " must be a positive integer");
    }
    return static_cast<std::size_t>(value);
}

std::size_t parseNonnegativeSize(
    const std::string& text,
    const char* option) {
    if (!text.empty() && text.front() == '-') {
        throw std::invalid_argument(
            std::string(option) + " must be zero or greater");
    }

    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            std::string(option) + " must be zero or greater");
    }
    return static_cast<std::size_t>(value);
}

Options parseOptions(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto requireValue = [&](const char* option) -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    std::string("Missing value for ") + option);
            }
            return argv[++index];
        };

        if (argument == "--seconds") {
            options.seconds = parsePositiveSize(
                requireValue("--seconds"), "--seconds");
        } else if (argument == "--callback-frames") {
            options.callbackFrames = parsePositiveSize(
                requireValue("--callback-frames"), "--callback-frames");
        } else if (argument == "--warmup-blocks") {
            options.warmupBlocks = parseNonnegativeSize(
                requireValue("--warmup-blocks"), "--warmup-blocks");
        } else if (argument == "--repetitions") {
            options.repetitions = parsePositiveSize(
                requireValue("--repetitions"), "--repetitions");
        } else if (argument == "--dump-dir") {
            options.dumpDirectory = requireValue("--dump-dir");
        } else if (argument == "--help") {
            std::cout
                << "Usage: gtcrn_streaming_resampler_test [options]\n"
                << "  --seconds N          Synthetic audio seconds per pass (default 2)\n"
                << "  --callback-frames N  48 kHz input block size (default 128)\n"
                << "  --warmup-blocks N    Untimed warm-up blocks (default 100)\n"
                << "  --repetitions N      Measured passes (default 10)\n"
                << "  --dump-dir PATH      Write raw float32 diagnostic signals\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }
    return options;
}

// 여러 음성 대역 주파수를 합친 결정론적 파형이다. 동일 입력으로 one-shot,
// block streaming, reset 및 round-trip 결과를 반복 비교할 수 있다.
std::vector<float> generateTestSignal(std::size_t sampleCount) {
    constexpr double sampleRate = static_cast<double>(
        voice::StreamingResamplerFormat::kDeviceSampleRate);
    std::vector<float> signal(sampleCount, 0.0F);

    for (std::size_t index = 0; index < signal.size(); ++index) {
        const double time = static_cast<double>(index) / sampleRate;
        const double sample =
            0.24 * std::sin(2.0 * kPi * 440.0 * time) +
            0.20 * std::sin(2.0 * kPi * 1000.0 * time + 0.2) +
            0.14 * std::sin(2.0 * kPi * 3500.0 * time + 0.4) +
            0.10 * std::sin(2.0 * kPi * 6000.0 * time + 0.6);
        signal[index] = static_cast<float>(sample);
    }
    return signal;
}

std::vector<float> generateTone(
    double frequencyHz,
    std::size_t sampleCount,
    double sampleRate,
    float amplitude = 0.5F) {
    std::vector<float> signal(sampleCount, 0.0F);
    for (std::size_t index = 0; index < signal.size(); ++index) {
        const double phase =
            2.0 * kPi * frequencyHz * static_cast<double>(index) /
            sampleRate;
        signal[index] =
            amplitude * static_cast<float>(std::sin(phase));
    }
    return signal;
}

void appendSamples(
    std::vector<float>& destination,
    const float* source,
    std::size_t count) {
    // std::vector<float>(0).data()는 nullptr일 수 있다. 출력이 0개인 호출은
    // 정상적인 decimation phase이므로 nullptr에 pointer arithmetic을 하지
    // 않고 바로 반환한다.
    if (count == 0) {
        return;
    }
    destination.insert(destination.end(), source, source + count);
}

bool allFinite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

// 기존 객체의 내부 상태를 유지하면서 input을 blockFrames 크기로 나누어
// 처리한다. 새 객체를 넘기면 one-shot과 streaming 결과를 같은 함수로 만들
// 수 있고, reset한 같은 객체도 다시 전달할 수 있다.
std::vector<float> runDownsample(
    voice::StreamingResampler48To16& resampler,
    const std::vector<float>& input,
    std::size_t blockFrames) {
    if (blockFrames == 0) {
        throw std::invalid_argument("Downsample block size must be positive");
    }

    std::vector<float> output;
    output.reserve(
        (input.size() + voice::StreamingResamplerFormat::kRateFactor - 1) /
        voice::StreamingResamplerFormat::kRateFactor);

    std::size_t inputOffset = 0;
    while (inputOffset < input.size()) {
        const std::size_t count =
            std::min(blockFrames, input.size() - inputOffset);
        const std::size_t capacity =
            resampler.expectedOutputSamples(count);
        std::vector<float> blockOutput(capacity, 0.0F);

        const voice::ResampleResult result = resampler.process(
            input.data() + inputOffset,
            count,
            blockOutput.data(),
            blockOutput.size());
        if (result.inputConsumed != count ||
            result.outputProduced != capacity) {
            throw std::runtime_error(
                "Downsampler did not consume the complete input block");
        }

        appendSamples(output, blockOutput.data(), result.outputProduced);
        inputOffset += result.inputConsumed;
    }
    return output;
}

std::vector<float> runUpsample(
    voice::StreamingResampler16To48& resampler,
    const std::vector<float>& input,
    std::size_t blockFrames) {
    if (blockFrames == 0) {
        throw std::invalid_argument("Upsample block size must be positive");
    }

    std::vector<float> output;
    output.reserve(
        voice::StreamingResampler16To48::expectedOutputSamples(input.size()));

    std::size_t inputOffset = 0;
    while (inputOffset < input.size()) {
        const std::size_t count =
            std::min(blockFrames, input.size() - inputOffset);
        const std::size_t capacity =
            voice::StreamingResampler16To48::expectedOutputSamples(count);
        std::vector<float> blockOutput(capacity, 0.0F);

        const voice::ResampleResult result = resampler.process(
            input.data() + inputOffset,
            count,
            blockOutput.data(),
            blockOutput.size());
        if (result.inputConsumed != count ||
            result.outputProduced != capacity) {
            throw std::runtime_error(
                "Upsampler did not consume the complete input block");
        }

        appendSamples(output, blockOutput.data(), result.outputProduced);
        inputOffset += result.inputConsumed;
    }
    return output;
}

ErrorSummary compareValues(
    const std::vector<float>& reference,
    const std::vector<float>& candidate,
    const char* label) {
    if (reference.size() != candidate.size()) {
        throw std::runtime_error(
            std::string(label) + " sample count mismatch: reference=" +
            std::to_string(reference.size()) + ", candidate=" +
            std::to_string(candidate.size()));
    }

    ErrorSummary summary;
    if (reference.empty()) {
        return summary;
    }

    double absoluteSum = 0.0;
    double squaredSum = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        const double difference = std::abs(
            static_cast<double>(reference[index]) -
            static_cast<double>(candidate[index]));
        summary.maxAbsolute = std::max(summary.maxAbsolute, difference);
        absoluteSum += difference;
        squaredSum += difference * difference;
    }
    summary.meanAbsolute = absoluteSum / reference.size();
    summary.rms = std::sqrt(squaredSum / reference.size());
    return summary;
}

// reference의 첫 sample과 candidate[candidateOffset]을 같은 시간으로 보고
// 두 파형을 비교한다. Causal FIR의 group delay를 보정한 round-trip 오차에
// 사용한다.
ErrorSummary compareWithOffset(
    const std::vector<float>& reference,
    const std::vector<float>& candidate,
    std::size_t candidateOffset) {
    if (candidateOffset >= candidate.size()) {
        throw std::runtime_error("Round-trip offset exceeds output size");
    }

    const std::size_t count =
        std::min(reference.size(), candidate.size() - candidateOffset);
    ErrorSummary summary;
    double absoluteSum = 0.0;
    double squaredSum = 0.0;

    for (std::size_t index = 0; index < count; ++index) {
        const double difference = std::abs(
            static_cast<double>(reference[index]) -
            static_cast<double>(candidate[index + candidateOffset]));
        summary.maxAbsolute = std::max(summary.maxAbsolute, difference);
        absoluteSum += difference;
        squaredSum += difference * difference;
    }

    summary.meanAbsolute = absoluteSum / count;
    summary.rms = std::sqrt(squaredSum / count);
    return summary;
}

double calculateRms(
    const std::vector<float>& values,
    std::size_t beginIndex) {
    if (beginIndex >= values.size()) {
        throw std::runtime_error("RMS skip is larger than the signal");
    }

    double squaredSum = 0.0;
    for (std::size_t index = beginIndex; index < values.size(); ++index) {
        const double value = values[index];
        squaredSum += value * value;
    }
    return std::sqrt(squaredSum /
                     static_cast<double>(values.size() - beginIndex));
}

double calculateGainDb(double inputRms, double outputRms) {
    constexpr double minimumMagnitude = 1.0e-20;
    return 20.0 * std::log10(
        std::max(outputRms, minimumMagnitude) /
        std::max(inputRms, minimumMagnitude));
}

std::size_t findAbsolutePeakIndex(const std::vector<float>& values) {
    if (values.empty()) {
        throw std::runtime_error("Cannot find a peak in an empty signal");
    }

    std::size_t peakIndex = 0;
    float peakMagnitude = std::abs(values.front());
    for (std::size_t index = 1; index < values.size(); ++index) {
        const float magnitude = std::abs(values[index]);
        if (magnitude > peakMagnitude) {
            peakMagnitude = magnitude;
            peakIndex = index;
        }
    }
    return peakIndex;
}

double maximumDcError(
    const std::vector<float>& values,
    std::size_t skipSamples) {
    if (skipSamples >= values.size()) {
        throw std::runtime_error("DC skip is larger than the signal");
    }

    double maximum = 0.0;
    for (std::size_t index = skipSamples; index < values.size(); ++index) {
        maximum = std::max(
            maximum,
            std::abs(static_cast<double>(values[index]) - 1.0));
    }
    return maximum;
}

TimingSummary summarizeTiming(const std::vector<double>& samples) {
    if (samples.empty()) {
        throw std::runtime_error("No timing samples were collected");
    }

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());

    auto percentile = [&](double fraction) {
        const double position =
            fraction * static_cast<double>(sorted.size() - 1);
        const std::size_t lower = static_cast<std::size_t>(position);
        const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
        const double interpolation = position - static_cast<double>(lower);
        return sorted[lower] * (1.0 - interpolation) +
               sorted[upper] * interpolation;
    };

    double sum = 0.0;
    for (double sample : samples) {
        sum += sample;
    }

    TimingSummary summary;
    summary.mean = sum / static_cast<double>(samples.size());
    summary.p50 = percentile(0.50);
    summary.p95 = percentile(0.95);
    summary.p99 = percentile(0.99);
    summary.maximum = sorted.back();
    return summary;
}

// 출력 버퍼가 일부러 부족한 상황을 만든다. process()가 반환한
// inputConsumed부터 다시 호출해도 one-shot 결과가 그대로 복원되어야 한다.
std::vector<float> runDownsampleWithBackpressure(
    const std::vector<float>& input) {
    voice::StreamingResampler48To16 resampler;
    constexpr std::size_t smallOutputCapacity = 7;
    std::vector<float> blockOutput(smallOutputCapacity, 0.0F);
    std::vector<float> output;

    std::size_t offset = 0;
    while (offset < input.size()) {
        const voice::ResampleResult result = resampler.process(
            input.data() + offset,
            input.size() - offset,
            blockOutput.data(),
            blockOutput.size());
        if (result.inputConsumed == 0 && result.outputProduced == 0) {
            throw std::runtime_error("Downsample backpressure made no progress");
        }
        appendSamples(output, blockOutput.data(), result.outputProduced);
        offset += result.inputConsumed;
    }
    return output;
}

std::vector<float> runUpsampleWithBackpressure(
    const std::vector<float>& input) {
    voice::StreamingResampler16To48 resampler;

    // 17칸 중 실제로는 완전한 3-sample 묶음 5개, 즉 15칸만 사용된다.
    constexpr std::size_t smallOutputCapacity = 17;
    std::vector<float> blockOutput(smallOutputCapacity, 0.0F);
    std::vector<float> output;

    std::size_t offset = 0;
    while (offset < input.size()) {
        const voice::ResampleResult result = resampler.process(
            input.data() + offset,
            input.size() - offset,
            blockOutput.data(),
            blockOutput.size());
        if (result.inputConsumed == 0 && result.outputProduced == 0) {
            throw std::runtime_error("Upsample backpressure made no progress");
        }
        appendSamples(output, blockOutput.data(), result.outputProduced);
        offset += result.inputConsumed;
    }
    return output;
}

PerformanceResult measurePerformance(
    const std::vector<float>& input,
    const Options& options) {
    using Clock = std::chrono::steady_clock;

    const std::size_t maximumDownsampleOutput =
        (options.callbackFrames +
         voice::StreamingResamplerFormat::kRateFactor - 1) /
            voice::StreamingResamplerFormat::kRateFactor +
        1;
    std::vector<float> downsampleOutput(maximumDownsampleOutput, 0.0F);
    std::vector<float> upsampleOutput(
        maximumDownsampleOutput *
            voice::StreamingResamplerFormat::kRateFactor,
        0.0F);

    voice::StreamingResampler48To16 downsampler;
    voice::StreamingResampler16To48 upsampler;

    // 첫 실행의 instruction/data cache 준비 비용이 통계에 섞이지 않도록
    // 동일 크기 블록을 지정된 횟수만큼 먼저 처리한다.
    const std::size_t warmupCount =
        std::min(options.callbackFrames, input.size());
    for (std::size_t block = 0; block < options.warmupBlocks; ++block) {
        const voice::ResampleResult downResult = downsampler.process(
            input.data(),
            warmupCount,
            downsampleOutput.data(),
            downsampleOutput.size());
        const voice::ResampleResult upResult = upsampler.process(
            downsampleOutput.data(),
            downResult.outputProduced,
            upsampleOutput.data(),
            upsampleOutput.size());
        if (downResult.inputConsumed != warmupCount ||
            upResult.inputConsumed != downResult.outputProduced) {
            throw std::runtime_error("Warm-up output capacity is insufficient");
        }
    }

    PerformanceResult performance;
    const std::size_t blocksPerPass =
        (input.size() + options.callbackFrames - 1) /
        options.callbackFrames;
    const std::size_t measuredBlocks =
        blocksPerPass * options.repetitions;
    performance.downsampleMilliseconds.reserve(measuredBlocks);
    performance.upsampleMilliseconds.reserve(measuredBlocks);
    performance.totalMilliseconds.reserve(measuredBlocks);

    const double callbackBudgetMilliseconds =
        1000.0 * static_cast<double>(options.callbackFrames) /
        static_cast<double>(
            voice::StreamingResamplerFormat::kDeviceSampleRate);

    for (std::size_t repetition = 0;
         repetition < options.repetitions;
         ++repetition) {
        downsampler.reset();
        upsampler.reset();

        std::size_t offset = 0;
        while (offset < input.size()) {
            const std::size_t blockFrames =
                std::min(options.callbackFrames, input.size() - offset);

            const auto totalStart = Clock::now();
            const voice::ResampleResult downResult = downsampler.process(
                input.data() + offset,
                blockFrames,
                downsampleOutput.data(),
                downsampleOutput.size());
            const auto downsampleEnd = Clock::now();

            const voice::ResampleResult upResult = upsampler.process(
                downsampleOutput.data(),
                downResult.outputProduced,
                upsampleOutput.data(),
                upsampleOutput.size());
            const auto totalEnd = Clock::now();

            if (downResult.inputConsumed != blockFrames ||
                upResult.inputConsumed != downResult.outputProduced) {
                performance.allSamplesConsumed = false;
            }

            const double downMilliseconds =
                std::chrono::duration<double, std::milli>(
                    downsampleEnd - totalStart)
                    .count();
            const double upMilliseconds =
                std::chrono::duration<double, std::milli>(
                    totalEnd - downsampleEnd)
                    .count();
            const double totalMilliseconds =
                std::chrono::duration<double, std::milli>(
                    totalEnd - totalStart)
                    .count();

            performance.downsampleMilliseconds.push_back(downMilliseconds);
            performance.upsampleMilliseconds.push_back(upMilliseconds);
            performance.totalMilliseconds.push_back(totalMilliseconds);
            if (totalMilliseconds > callbackBudgetMilliseconds) {
                ++performance.deadlineMisses;
            }

            offset += downResult.inputConsumed;
            if (downResult.inputConsumed == 0) {
                throw std::runtime_error(
                    "Performance pass made no input progress");
            }
        }

        performance.stateFinite =
            performance.stateFinite && downsampler.stateIsFinite() &&
            upsampler.stateIsFinite();
    }

    performance.measuredCallbacks = performance.totalMilliseconds.size();
    return performance;
}

void writeFloatFile(
    const std::filesystem::path& path,
    const std::vector<float>& values) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot create dump file: " + path.string());
    }
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!stream) {
        throw std::runtime_error("Failed to write dump file: " + path.string());
    }
}

const char* passText(bool passed) noexcept { return passed ? "PASS" : "FAIL"; }

void printTiming(const char* label, const TimingSummary& summary) {
    std::cout << label << " mean/P50/P95/P99/max: "
              << summary.mean << '/' << summary.p50 << '/'
              << summary.p95 << '/' << summary.p99 << '/'
              << summary.maximum << " ms\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parseOptions(argc, argv);
        constexpr std::size_t deviceRate =
            voice::StreamingResamplerFormat::kDeviceSampleRate;
        constexpr std::size_t modelRate =
            voice::StreamingResamplerFormat::kModelSampleRate;
        constexpr std::size_t rateFactor =
            voice::StreamingResamplerFormat::kRateFactor;

        if (options.seconds >
            std::numeric_limits<std::size_t>::max() / deviceRate) {
            throw std::invalid_argument("--seconds is too large");
        }
        const std::size_t inputSampleCount = options.seconds * deviceRate;
        const std::vector<float> input =
            generateTestSignal(inputSampleCount);

        // 1) 같은 입력을 한 번에 처리한 결과와 128-frame callback처럼 나눈
        // 결과를 비교한다. 결과가 같으면 block 경계에서 history나 phase가
        // 손실되지 않았다는 뜻이다.
        voice::StreamingResampler48To16 downOneShotResampler;
        const std::vector<float> downOneShot = runDownsample(
            downOneShotResampler, input, input.size());

        voice::StreamingResampler48To16 downStreamingResampler;
        const std::vector<float> downStreaming = runDownsample(
            downStreamingResampler, input, options.callbackFrames);
        const ErrorSummary downBoundaryError = compareValues(
            downOneShot, downStreaming, "Downsample block continuity");

        voice::StreamingResampler16To48 upOneShotResampler;
        const std::vector<float> upOneShot = runUpsample(
            upOneShotResampler, downOneShot, downOneShot.size());

        voice::StreamingResampler16To48 upStreamingResampler;
        const std::size_t modelBlockFrames =
            std::max<std::size_t>(1, options.callbackFrames / rateFactor + 1);
        const std::vector<float> upStreaming = runUpsample(
            upStreamingResampler, downStreaming, modelBlockFrames);
        const ErrorSummary upBoundaryError = compareValues(
            upOneShot, upStreaming, "Upsample block continuity");

        // 2) 작은 출력 버퍼 때문에 여러 번 중단되어도 inputConsumed 위치부터
        // 재개하면 one-shot 결과가 정확히 복원되는지 확인한다.
        const std::vector<float> downBackpressure =
            runDownsampleWithBackpressure(input);
        const ErrorSummary downBackpressureError = compareValues(
            downOneShot, downBackpressure, "Downsample backpressure");

        const std::vector<float> upBackpressure =
            runUpsampleWithBackpressure(downOneShot);
        const ErrorSummary upBackpressureError = compareValues(
            upOneShot, upBackpressure, "Upsample backpressure");

        // 3) 같은 객체를 reset하고 같은 신호를 다시 넣었을 때 이전 history가
        // 남지 않고 동일한 출력이 나오는지 검사한다.
        voice::StreamingResampler48To16 resetDownsampler;
        const std::vector<float> resetDownFirst = runDownsample(
            resetDownsampler, input, options.callbackFrames);
        resetDownsampler.reset();
        const std::vector<float> resetDownSecond = runDownsample(
            resetDownsampler, input, options.callbackFrames);
        const ErrorSummary downResetError = compareValues(
            resetDownFirst, resetDownSecond, "Downsample reset");

        voice::StreamingResampler16To48 resetUpsampler;
        const std::vector<float> resetUpFirst = runUpsample(
            resetUpsampler, downOneShot, modelBlockFrames);
        resetUpsampler.reset();
        const std::vector<float> resetUpSecond = runUpsample(
            resetUpsampler, downOneShot, modelBlockFrames);
        const ErrorSummary upResetError = compareValues(
            resetUpFirst, resetUpSecond, "Upsample reset");

        // 4) 128개의 48 kHz sample은 42.666개의 16 kHz sample에 해당한다.
        // phase가 유지되면 세 callback의 출력 개수는 43, 43, 42가 된다.
        voice::StreamingResampler48To16 patternResampler;
        std::vector<float> zeroCallback(128, 0.0F);
        std::vector<float> patternOutput(43, 0.0F);
        std::vector<std::size_t> outputPattern;
        for (std::size_t block = 0; block < 3; ++block) {
            const voice::ResampleResult result = patternResampler.process(
                zeroCallback.data(),
                zeroCallback.size(),
                patternOutput.data(),
                patternOutput.size());
            if (result.inputConsumed != zeroCallback.size()) {
                throw std::runtime_error(
                    "128-frame pattern test did not consume its input");
            }
            outputPattern.push_back(result.outputProduced);
        }
        const bool callbackPatternPassed =
            outputPattern == std::vector<std::size_t>{43, 43, 42};

        const std::size_t expectedDownsampleCount =
            (input.size() + rateFactor - 1) / rateFactor;
        const std::size_t expectedUpsampleCount =
            expectedDownsampleCount * rateFactor;
        const bool sampleCountPassed =
            downStreaming.size() == expectedDownsampleCount &&
            upStreaming.size() == expectedUpsampleCount &&
            downStreamingResampler.processedInputSamples() == input.size() &&
            downStreamingResampler.producedOutputSamples() ==
                downStreaming.size() &&
            upStreamingResampler.processedInputSamples() ==
                downStreaming.size() &&
            upStreamingResampler.producedOutputSamples() ==
                upStreaming.size();

        // 5) Impulse peak는 대칭 FIR의 group delay 위치에 나타나야 한다.
        std::vector<float> deviceImpulse(512, 0.0F);
        deviceImpulse.front() = 1.0F;
        voice::StreamingResampler48To16 impulseDownsampler;
        const std::vector<float> downImpulse = runDownsample(
            impulseDownsampler, deviceImpulse, options.callbackFrames);
        const std::size_t downImpulsePeak =
            findAbsolutePeakIndex(downImpulse);

        std::vector<float> modelImpulse(256, 0.0F);
        modelImpulse.front() = 1.0F;
        voice::StreamingResampler16To48 impulseUpsampler;
        const std::vector<float> upImpulse = runUpsample(
            impulseUpsampler, modelImpulse, modelBlockFrames);
        const std::size_t upImpulsePeak = findAbsolutePeakIndex(upImpulse);

        const bool impulseLatencyPassed =
            downImpulsePeak ==
                voice::StreamingResamplerFormat::
                    kFilterGroupDelayModelSamples &&
            upImpulsePeak ==
                voice::StreamingResamplerFormat::
                    kFilterGroupDelayDeviceSamples;

        // 6) 정상 상태의 상수 1 입력이 1로 유지되는지 확인한다. 초기 FIR
        // history가 0이므로 group delay보다 넉넉한 구간을 건너뛴다.
        std::vector<float> deviceDc(deviceRate, 1.0F);
        voice::StreamingResampler48To16 dcDownsampler;
        const std::vector<float> downDc = runDownsample(
            dcDownsampler, deviceDc, options.callbackFrames);
        const double downDcError = maximumDcError(downDc, 128);

        std::vector<float> modelDc(modelRate, 1.0F);
        voice::StreamingResampler16To48 dcUpsampler;
        const std::vector<float> upDc = runUpsample(
            dcUpsampler, modelDc, modelBlockFrames);
        const double upDcError = maximumDcError(upDc, 384);
        const bool dcGainPassed =
            downDcError <= kDcTolerance && upDcError <= kDcTolerance;

        // 7) 1 kHz와 6 kHz는 음성 통과대역, 10 kHz는 16 kHz 모델의
        // Nyquist를 넘는 저지대역 대표값이다. 다운샘플 후 RMS 비율로 실제
        // gain과 alias 억제를 확인한다.
        auto measureDownsampleGainDb = [&](double frequencyHz) {
            const std::vector<float> tone = generateTone(
                frequencyHz,
                deviceRate,
                static_cast<double>(deviceRate));
            voice::StreamingResampler48To16 toneResampler;
            const std::vector<float> result = runDownsample(
                toneResampler, tone, options.callbackFrames);

            // 각 시간축에서 동일한 32 ms 시작 transient를 제외한다.
            const double inputRms = calculateRms(tone, 1536);
            const double outputRms = calculateRms(result, 512);
            return calculateGainDb(inputRms, outputRms);
        };

        const double gain1kDb = measureDownsampleGainDb(1000.0);
        const double gain6kDb = measureDownsampleGainDb(6000.0);
        const double gain10kDb = measureDownsampleGainDb(10000.0);
        const bool frequencyResponsePassed =
            std::abs(gain1kDb) <= kPassbandToleranceDb &&
            std::abs(gain6kDb) <= kPassbandToleranceDb &&
            gain10kDb <= kMaximumStopbandDb;

        // 8) 두 FIR의 지연을 더한 126 device samples만큼 정렬한 뒤
        // 48→16→48 kHz 왕복 파형의 RMS 오차를 계산한다.
        constexpr std::size_t roundTripDelay =
            voice::StreamingResamplerFormat::
                kFilterGroupDelayDeviceSamples *
            2;
        const ErrorSummary roundTripError = compareWithOffset(
            input, upStreaming, roundTripDelay);
        const bool roundTripPassed =
            roundTripError.rms <= kRoundTripRmsTolerance;

        // 9) callback 한 번에 해당하는 다운/업샘플 처리시간을 측정한다.
        const PerformanceResult performance =
            measurePerformance(input, options);
        const TimingSummary downTiming = summarizeTiming(
            performance.downsampleMilliseconds);
        const TimingSummary upTiming = summarizeTiming(
            performance.upsampleMilliseconds);
        const TimingSummary totalTiming = summarizeTiming(
            performance.totalMilliseconds);

        const double callbackBudgetMilliseconds =
            1000.0 * static_cast<double>(options.callbackFrames) /
            static_cast<double>(deviceRate);
        const double realtimeFactor =
            totalTiming.mean / callbackBudgetMilliseconds;
        const double deadlineMissRatio =
            static_cast<double>(performance.deadlineMisses) /
            static_cast<double>(performance.measuredCallbacks);
        const bool timingPassed =
            totalTiming.p99 <= callbackBudgetMilliseconds &&
            deadlineMissRatio <= kMaximumDeadlineMissRatio;

        const bool boundaryPassed =
            downBoundaryError.maxAbsolute <= kBoundaryTolerance &&
            upBoundaryError.maxAbsolute <= kBoundaryTolerance;
        const bool backpressurePassed =
            downBackpressureError.maxAbsolute <= kBoundaryTolerance &&
            upBackpressureError.maxAbsolute <= kBoundaryTolerance;
        const bool resetPassed =
            downResetError.maxAbsolute <= kResetTolerance &&
            upResetError.maxAbsolute <= kResetTolerance;
        const bool finitePassed =
            allFinite(downStreaming) && allFinite(upStreaming) &&
            downStreamingResampler.stateIsFinite() &&
            upStreamingResampler.stateIsFinite() &&
            performance.stateFinite;

        if (!options.dumpDirectory.empty()) {
            std::filesystem::create_directories(options.dumpDirectory);
            writeFloatFile(
                options.dumpDirectory / "resampler_input_48k.bin", input);
            writeFloatFile(
                options.dumpDirectory / "resampler_downsampled_16k.bin",
                downStreaming);
            writeFloatFile(
                options.dumpDirectory / "resampler_roundtrip_48k.bin",
                upStreaming);
            writeFloatFile(
                options.dumpDirectory / "resampler_down_impulse_16k.bin",
                downImpulse);
            writeFloatFile(
                options.dumpDirectory / "resampler_up_impulse_48k.bin",
                upImpulse);
        }

        std::cout << std::fixed << std::setprecision(6);
        std::cout
            << "[GTCRN C++ Streaming Resampler test]\n"
            << "Format: " << deviceRate << " Hz -> " << modelRate
            << " Hz -> " << deviceRate << " Hz, ratio=" << rateFactor
            << ":1\n"
            << "FIR: "
            << voice::StreamingResamplerFormat::kFilterTaps
            << " taps, Blackman-windowed sinc, cutoff=8000 Hz\n"
            << "Filter delay: "
            << voice::StreamingResamplerFormat::
                   kFilterGroupDelayDeviceSamples
            << " device samples / "
            << voice::StreamingResamplerFormat::
                   kFilterGroupDelayModelSamples
            << " model samples (1.312500 ms each direction)\n"
            << "Input samples per pass: " << input.size() << '\n'
            << "Callback frames: " << options.callbackFrames << " ("
            << callbackBudgetMilliseconds << " ms)\n"
            << "Measured callbacks: " << performance.measuredCallbacks
            << '\n'
            << "128-frame downsample pattern: " << outputPattern[0] << '/'
            << outputPattern[1] << '/' << outputPattern[2] << '\n'
            << "Sample counts (input/downsampled/round-trip): "
            << input.size() << '/' << downStreaming.size() << '/'
            << upStreaming.size() << '\n';

        std::cout << std::scientific << std::setprecision(8)
                  << "One-shot/block max error (down/up): "
                  << downBoundaryError.maxAbsolute << '/'
                  << upBoundaryError.maxAbsolute << '\n'
                  << "Backpressure max error (down/up): "
                  << downBackpressureError.maxAbsolute << '/'
                  << upBackpressureError.maxAbsolute << '\n'
                  << "Reset max error (down/up): "
                  << downResetError.maxAbsolute << '/'
                  << upResetError.maxAbsolute << '\n'
                  << "DC max error (down/up): " << downDcError << '/'
                  << upDcError << '\n'
                  << "Round-trip max/mean/RMS error: "
                  << roundTripError.maxAbsolute << '/'
                  << roundTripError.meanAbsolute << '/'
                  << roundTripError.rms << '\n';

        std::cout << std::fixed << std::setprecision(4)
                  << "Impulse peak (down/up): " << downImpulsePeak << '/'
                  << upImpulsePeak << " samples\n"
                  << "Downsample gain (1k/6k/10k): " << gain1kDb << '/'
                  << gain6kDb << '/' << gain10kDb << " dB\n";
        printTiming("Downsample", downTiming);
        printTiming("Upsample", upTiming);
        printTiming("Combined resampling", totalTiming);
        std::cout << "Callback budget: " << callbackBudgetMilliseconds
                  << " ms\n"
                  << "Resampling RTF: " << realtimeFactor << '\n'
                  << "Deadline misses: " << performance.deadlineMisses << '/'
                  << performance.measuredCallbacks << " ("
                  << deadlineMissRatio * 100.0 << "%)\n"
                  << "All output/state finite: "
                  << (finitePassed ? "yes" : "no") << "\n\n"
                  << "[Checks]\n"
                  << "Sample count: " << passText(sampleCountPassed) << '\n'
                  << "128-frame phase pattern: "
                  << passText(callbackPatternPassed) << '\n'
                  << "Block continuity: " << passText(boundaryPassed) << '\n'
                  << "Output backpressure: "
                  << passText(backpressurePassed) << '\n'
                  << "Reset reproducibility: " << passText(resetPassed)
                  << '\n'
                  << "Impulse latency: " << passText(impulseLatencyPassed)
                  << '\n'
                  << "DC gain: " << passText(dcGainPassed) << '\n'
                  << "Passband/stopband: "
                  << passText(frequencyResponsePassed) << '\n'
                  << "Round-trip waveform: " << passText(roundTripPassed)
                  << '\n'
                  << "Timing: " << passText(timingPassed) << '\n'
                  << "Finite values: " << passText(finitePassed) << '\n';

        if (!options.dumpDirectory.empty()) {
            std::cout << "Diagnostic dumps: "
                      << std::filesystem::absolute(options.dumpDirectory)
                      << '\n';
        }

        const bool passed =
            sampleCountPassed && callbackPatternPassed && boundaryPassed &&
            backpressurePassed && resetPassed && impulseLatencyPassed &&
            dcGainPassed && frequencyResponsePassed && roundTripPassed &&
            timingPassed && finitePassed && performance.allSamplesConsumed;

        if (!passed) {
            std::cerr << "GTCRN C++ Streaming Resampler test failed.\n";
            return EXIT_FAILURE;
        }

        std::cout << "GTCRN C++ Streaming Resampler test passed.\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
