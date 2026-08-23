// 이 파일은 48 kHz 장치 형식부터 16 kHz GTCRN ONNX를 거쳐 다시 48 kHz
// 출력으로 돌아오는 C++ Streaming 파이프라인을 실제 오디오 장치 없이
// 검증하는 실행 프로그램이다.
//
// 한 번의 실행에서 다음 세 경로를 순서대로 확인한다.
//   1. resample: 48/16/48 kHz 리샘플러와 FIFO만 연결
//   2. identity: Streaming STFT/ISTFT까지 연결하고 ONNX는 생략
//   3. enhance: GTCRN ONNX를 포함한 전체 처리 경로
//
// 검증 항목은 sample/frame 수, 128-frame callback 시간축, FIFO
// overflow/underflow, 시작 silence, reset 재현성, 입력 복원 RMS, GTCRN 출력
// 변화, NaN/Inf, 단계별 처리시간과 callback deadline이다. --dump-dir을
// 지정하면 raw float32와 청취 가능한 mono PCM16 WAV도 함께 생성한다.

#include "audio/gtcrn_streaming_pipeline.h"
#include "audio/streaming_resampler.h"
#include "audio/streaming_stft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

// 합성 신호 생성에 사용하는 원주율 상수다.
constexpr double kPi = 3.141592653589793238462643383279502884;

// 구조 비교와 실시간 처리 판정에 사용하는 기본 허용 범위다.
constexpr double kDefaultResetTolerance = 1.0e-7;
constexpr double kDefaultRoundTripRmsTolerance = 1.0e-3;
constexpr double kMinimumEnhancementDifferenceRms = 1.0e-6;
constexpr double kMaximumDeadlineMissRatio = 0.01;

// 명령행에서 변경할 수 있는 테스트 설정이다.
struct Options {
    // 검증된 GTCRN ONNX 모델의 기본 위치다.
    std::filesystem::path modelPath =
        "third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx";

    // 선택적인 48 kHz mono raw float32 입력이다. 비어 있으면 합성 신호를
    // 사용하고, 지정하면 --seconds 대신 파일 전체를 처리한다.
    std::filesystem::path inputPath;

    // 선택적인 raw/WAV 결과 저장 위치다.
    std::filesystem::path dumpDirectory;

    // 합성 입력 한 pass의 길이다.
    std::size_t seconds = 2;

    // 실제 WASAPI 실험을 모사할 48 kHz callback frame 수다.
    std::size_t callbackFrames = 128;

    // Enhance 성능 측정 전 ONNX Runtime 워밍업 frame 수다.
    std::size_t warmupFrames = 100;

    // Reset 재현성과 성능 통계를 위한 enhance mode 반복 횟수다.
    std::size_t repetitions = 10;

    // ONNX Runtime intra-op thread 수다.
    int threads = 1;

    // 반복 출력 사이에서 허용할 최대 절대 오차다.
    double resetTolerance = kDefaultResetTolerance;

    // 지연 정렬 후 resample/identity 왕복 파형의 RMS 허용 오차다.
    double roundTripRmsTolerance = kDefaultRoundTripRmsTolerance;
};

// 두 파형 차이를 최대/평균/RMS 세 가지 방식으로 표현한다.
struct ErrorSummary {
    double maxAbsolute = 0.0;
    double meanAbsolute = 0.0;
    double rms = 0.0;
};

// 처리시간 표시에 사용하는 평균과 percentile 요약이다.
struct TimingSummary {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double maximum = 0.0;
};

// 한 pass에서 수집한 단계별 callback 처리시간이다. STFT/ONNX/ISTFT/up은
// 실제 model block이 실행된 callback의 0이 아닌 값만 저장한다.
struct TimingSamples {
    std::vector<double> downsample;
    std::vector<double> stft;
    std::vector<double> onnx;
    std::vector<double> istft;
    std::vector<double> upsample;
    std::vector<double> callbackTotal;
};

// 파이프라인 한 pass의 출력, 상태, 통계와 timing을 함께 보관한다.
struct PassResult {
    // 입력과 같은 길이의 48 kHz mono float 출력이다.
    std::vector<float> output;

    // Pass 종료 시 복사한 파이프라인 누적 통계다.
    voice::GtcrnStreamingPipelineStatistics statistics{};

    // Pass 안의 단계별 실행시간 표본이다.
    TimingSamples timing;

    // Pass 종료 시 입력/출력 FIFO에 남은 sample 수다.
    std::size_t inputFifoSamples = 0;
    std::size_t outputFifoSamples = 0;

    // 설정으로부터 계산된 시작 출력 silence 길이다.
    std::size_t startupSilenceSamples = 0;

    // 모든 출력과 DSP 상태가 유한값인지 나타낸다.
    bool allFinite = true;
};

// 양의 정수 명령행 인수를 안전하게 변환한다.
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

// 0을 허용하는 정수 명령행 인수를 안전하게 변환한다.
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

// 음수가 아닌 유한 실수 명령행 인수를 안전하게 변환한다.
double parseNonnegativeDouble(
    const std::string& text,
    const char* option) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(
            std::string(option) + " must be finite and zero or greater");
    }
    return value;
}

// 명령행 인수를 Options 구조체로 변환하고 --help를 처리한다.
Options parseOptions(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];

        // 현재 option 바로 다음 문자열을 값으로 읽는다.
        auto requireValue = [&](const char* option) -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    std::string("Missing value for ") + option);
            }
            return argv[++index];
        };

        if (argument == "--model") {
            options.modelPath = requireValue("--model");
        } else if (argument == "--input") {
            options.inputPath = requireValue("--input");
        } else if (argument == "--dump-dir") {
            options.dumpDirectory = requireValue("--dump-dir");
        } else if (argument == "--seconds") {
            options.seconds = parsePositiveSize(
                requireValue("--seconds"), "--seconds");
        } else if (argument == "--callback-frames") {
            options.callbackFrames = parsePositiveSize(
                requireValue("--callback-frames"), "--callback-frames");
        } else if (argument == "--warmup-frames") {
            options.warmupFrames = parseNonnegativeSize(
                requireValue("--warmup-frames"), "--warmup-frames");
        } else if (argument == "--repetitions") {
            options.repetitions = parsePositiveSize(
                requireValue("--repetitions"), "--repetitions");
        } else if (argument == "--threads") {
            options.threads = static_cast<int>(parsePositiveSize(
                requireValue("--threads"), "--threads"));
        } else if (argument == "--reset-tolerance") {
            options.resetTolerance = parseNonnegativeDouble(
                requireValue("--reset-tolerance"), "--reset-tolerance");
        } else if (argument == "--roundtrip-rms-tolerance") {
            options.roundTripRmsTolerance = parseNonnegativeDouble(
                requireValue("--roundtrip-rms-tolerance"),
                "--roundtrip-rms-tolerance");
        } else if (argument == "--help") {
            std::cout
                << "Usage: gtcrn_streaming_pipeline_test [options]\n"
                << "  --model PATH               GTCRN ONNX model\n"
                << "  --input PATH               Optional 48 kHz mono float32 raw input\n"
                << "  --seconds N                Synthetic input seconds (default 2)\n"
                << "  --callback-frames N        48 kHz callback size (default 128)\n"
                << "  --warmup-frames N          ONNX warm-up frames (default 100)\n"
                << "  --repetitions N            Enhance measured passes (default 10)\n"
                << "  --threads N                ONNX intra-op threads (default 1)\n"
                << "  --reset-tolerance X        Reset max error (default 1e-7)\n"
                << "  --roundtrip-rms-tolerance X  Identity RMS limit (default 1e-3)\n"
                << "  --dump-dir PATH            Write raw float32 and mono WAV files\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }
    return options;
}

// 음성의 기본주기와 여러 배음, 대역 내 간섭 성분을 합쳐 GTCRN이 완전히
// 동일한 입력을 반복해서 받을 수 있는 결정론적 합성 신호를 만든다.
// 모든 성분을 8 kHz 아래에 두므로 anti-alias filter가 의도적으로 제거한
// 초고역 때문에 resample/identity 복원 오차가 커지는 것을 피할 수 있다.
std::vector<float> generateSyntheticInput(std::size_t sampleCount) {
    constexpr double sampleRate = static_cast<double>(
        voice::StreamingResamplerFormat::kDeviceSampleRate);

    std::vector<float> signal(sampleCount, 0.0F);

    for (std::size_t index = 0; index < signal.size(); ++index) {
        const double time = static_cast<double>(index) / sampleRate;

        // 약 3 Hz로 천천히 변하는 envelope가 음절 크기 변화를 모사한다.
        const double envelope =
            0.55 + 0.45 * std::sin(2.0 * kPi * 3.0 * time);
        const double voiced = envelope * (
            0.24 * std::sin(2.0 * kPi * 180.0 * time) +
            0.12 * std::sin(2.0 * kPi * 360.0 * time + 0.2) +
            0.07 * std::sin(2.0 * kPi * 720.0 * time + 0.4) +
            0.04 * std::sin(2.0 * kPi * 1440.0 * time + 0.6));

        // 서로 정수배가 아닌 네 주파수를 합쳐 광대역 간섭과 비슷한
        // 결정론적 성분을 만든다. 가장 높은 6173 Hz도 8 kHz보다 낮다.
        const double inBandInterference =
            0.026 * std::sin(2.0 * kPi * 931.0 * time + 0.1) +
            0.021 * std::sin(2.0 * kPi * 2237.0 * time + 0.7) +
            0.017 * std::sin(2.0 * kPi * 4211.0 * time + 1.1) +
            0.012 * std::sin(2.0 * kPi * 6173.0 * time + 1.7);

        signal[index] = static_cast<float>(voiced + inBandInterference);
    }
    return signal;
}

// Raw little-endian float32 파일 전체를 48 kHz mono 입력으로 읽는다.
std::vector<float> readFloatFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open float input: " + path.string());
    }

    // 파일 byte 수가 float 크기의 배수인지 확인한다.
    const std::streamoff byteCount = stream.tellg();
    if (byteCount <= 0 ||
        byteCount % static_cast<std::streamoff>(sizeof(float)) != 0) {
        throw std::runtime_error(
            "Float input size is empty or invalid: " + path.string());
    }

    std::vector<float> values(
        static_cast<std::size_t>(byteCount) / sizeof(float));
    stream.seekg(0, std::ios::beg);
    stream.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(byteCount));
    if (!stream) {
        throw std::runtime_error("Failed to read float input: " + path.string());
    }
    return values;
}

// 입력 길이를 callback frame 수의 배수로 만들기 위해 끝에 silence를 붙인다.
std::size_t padToCallbackBoundary(
    std::vector<float>& input,
    std::size_t callbackFrames) {
    const std::size_t remainder = input.size() % callbackFrames;
    const std::size_t padding =
        remainder == 0 ? 0 : callbackFrames - remainder;
    input.resize(input.size() + padding, 0.0F);
    return padding;
}

// Float 배열 전체가 NaN/Inf 없이 유한한지 확인한다.
bool allFinite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

// 파이프라인을 입력 끝까지 callbackFrames 단위로 실행하고 출력·통계·시간을
// PassResult에 수집한다. 함수는 pipeline을 reset하지 않으므로 호출자가
// pass 시작 전 reset 또는 warmUp을 명시적으로 수행한다.
PassResult runPass(
    voice::GtcrnStreamingPipeline& pipeline,
    const std::vector<float>& input) {
    const std::size_t callbackFrames =
        pipeline.configuration().callbackFrames;
    if (input.empty() || input.size() % callbackFrames != 0) {
        throw std::invalid_argument(
            "Pipeline input must be a non-empty callback multiple");
    }

    PassResult result;
    result.output.resize(input.size(), 0.0F);
    result.startupSilenceSamples = pipeline.startupSilenceSamples();

    const std::size_t callbackCount = input.size() / callbackFrames;
    result.timing.downsample.reserve(callbackCount);
    result.timing.stft.reserve(callbackCount);
    result.timing.onnx.reserve(callbackCount);
    result.timing.istft.reserve(callbackCount);
    result.timing.upsample.reserve(callbackCount);
    result.timing.callbackTotal.reserve(callbackCount);

    for (std::size_t offset = 0;
         offset < input.size();
         offset += callbackFrames) {
        pipeline.processBlock(
            input.data() + offset,
            result.output.data() + offset,
            callbackFrames);

        // 가장 최근 callback의 timing을 값으로 복사한다. 0인 단계는 해당
        // callback에서 model block이 실행되지 않았다는 뜻이므로 frame 단위
        // percentile 표본에서는 제외한다.
        const voice::GtcrnStreamingPipelineBlockTiming timing =
            pipeline.lastBlockTiming();
        result.timing.downsample.push_back(timing.downsampleMilliseconds);
        if (timing.stftMilliseconds > 0.0) {
            result.timing.stft.push_back(timing.stftMilliseconds);
        }
        if (timing.onnxMilliseconds > 0.0) {
            result.timing.onnx.push_back(timing.onnxMilliseconds);
        }
        if (timing.istftMilliseconds > 0.0) {
            result.timing.istft.push_back(timing.istftMilliseconds);
        }
        if (timing.upsampleMilliseconds > 0.0) {
            result.timing.upsample.push_back(timing.upsampleMilliseconds);
        }
        result.timing.callbackTotal.push_back(timing.totalMilliseconds);
    }

    result.statistics = pipeline.statistics();
    result.inputFifoSamples = pipeline.inputFifoSamples();
    result.outputFifoSamples = pipeline.outputFifoSamples();
    result.allFinite =
        pipeline.stateIsFinite() && allFinite(result.output);
    return result;
}

// 동일 길이 두 파형의 최대·평균·RMS 오차를 계산한다.
ErrorSummary compareValues(
    const std::vector<float>& reference,
    const std::vector<float>& candidate,
    const char* label) {
    if (reference.size() != candidate.size()) {
        throw std::runtime_error(
            std::string(label) + " size mismatch: " +
            std::to_string(reference.size()) + " vs " +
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

// Causal pipeline 출력의 지연 sample을 건너뛴 뒤 입력과 비교한다.
ErrorSummary compareWithOutputDelay(
    const std::vector<float>& input,
    const std::vector<float>& output,
    std::size_t outputDelaySamples) {
    if (outputDelaySamples >= output.size()) {
        throw std::runtime_error(
            "Pipeline output delay is longer than the test signal");
    }

    const std::size_t comparisonCount = std::min(
        input.size(), output.size() - outputDelaySamples);
    double absoluteSum = 0.0;
    double squaredSum = 0.0;
    ErrorSummary summary;

    for (std::size_t index = 0; index < comparisonCount; ++index) {
        const double difference = std::abs(
            static_cast<double>(input[index]) -
            static_cast<double>(output[index + outputDelaySamples]));
        summary.maxAbsolute = std::max(summary.maxAbsolute, difference);
        absoluteSum += difference;
        squaredSum += difference * difference;
    }
    summary.meanAbsolute = absoluteSum / comparisonCount;
    summary.rms = std::sqrt(squaredSum / comparisonCount);
    return summary;
}

// 정렬 전 두 출력이 실제로 다른지 확인할 수 있도록 전체 RMS 차이를 구한다.
double calculateDifferenceRms(
    const std::vector<float>& first,
    const std::vector<float>& second) {
    return compareValues(first, second, "Output difference").rms;
}

// 입력된 처리시간 표본을 정렬하여 평균/P50/P95/P99/최대값을 계산한다.
TimingSummary summarizeTiming(const std::vector<double>& samples) {
    if (samples.empty()) {
        throw std::runtime_error("No timing samples were collected");
    }

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());

    // 인접 표본 사이를 선형 보간하여 percentile을 계산한다.
    auto percentile = [&](double fraction) {
        const double position =
            fraction * static_cast<double>(sorted.size() - 1);
        const std::size_t lower = static_cast<std::size_t>(position);
        const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
        const double weight = position - static_cast<double>(lower);
        return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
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

// source의 timing 표본을 destination 뒤에 붙여 반복 pass 전체 통계를 만든다.
void appendTiming(TimingSamples& destination, const TimingSamples& source) {
    destination.downsample.insert(
        destination.downsample.end(),
        source.downsample.begin(), source.downsample.end());
    destination.stft.insert(
        destination.stft.end(), source.stft.begin(), source.stft.end());
    destination.onnx.insert(
        destination.onnx.end(), source.onnx.begin(), source.onnx.end());
    destination.istft.insert(
        destination.istft.end(), source.istft.begin(), source.istft.end());
    destination.upsample.insert(
        destination.upsample.end(),
        source.upsample.begin(), source.upsample.end());
    destination.callbackTotal.insert(
        destination.callbackTotal.end(),
        source.callbackTotal.begin(), source.callbackTotal.end());
}

// 주어진 입력 길이와 mode에 대해 누적 counter, FIFO 잔량 및 오류 통계가
// 수학적으로 예상한 값과 같은지 검사한다.
bool validateStructure(
    const PassResult& pass,
    voice::GtcrnStreamingPipelineMode mode,
    std::size_t inputSamples,
    std::size_t callbackFrames) {
    constexpr std::size_t rate =
        voice::StreamingResamplerFormat::kRateFactor;
    constexpr std::size_t hop = voice::StreamingStftFormat::kHopSize;
    constexpr std::size_t deviceFramesPerBlock =
        voice::GtcrnStreamingPipeline::kDeviceFramesPerModelBlock;

    // Downsampler는 입력 index 0부터 3 samples 간격으로 출력한다.
    const std::size_t expectedDownsampled =
        (inputSamples + rate - 1) / rate;
    const std::size_t expectedModelBlocks = expectedDownsampled / hop;
    const std::size_t expectedInputFifo = expectedDownsampled % hop;
    const std::size_t expectedUpsampled =
        expectedModelBlocks * deviceFramesPerBlock;
    const std::size_t expectedCallbacks = inputSamples / callbackFrames;
    const std::size_t expectedOutputFifo =
        pass.startupSilenceSamples + expectedUpsampled - inputSamples;

    const bool usesStft =
        mode != voice::GtcrnStreamingPipelineMode::kResampleOnly;
    const bool usesOnnx =
        mode == voice::GtcrnStreamingPipelineMode::kEnhance;
    const std::size_t expectedStartupIstft =
        usesStft && expectedModelBlocks != 0 ? 1 : 0;
    const std::size_t expectedValidIstft =
        usesStft ? expectedModelBlocks - expectedStartupIstft : 0;

    const auto& statistics = pass.statistics;
    return statistics.callbacks == expectedCallbacks &&
           statistics.deviceInputSamples == inputSamples &&
           statistics.downsampledSamples == expectedDownsampled &&
           statistics.modelBlocks == expectedModelBlocks &&
           statistics.stftFrames ==
               (usesStft ? expectedModelBlocks : 0) &&
           statistics.onnxFrames ==
               (usesOnnx ? expectedModelBlocks : 0) &&
           statistics.validIstftBlocks == expectedValidIstft &&
           statistics.startupIstftBlocks == expectedStartupIstft &&
           statistics.upsampledSamples == expectedUpsampled &&
           statistics.deviceOutputSamples == inputSamples &&
           statistics.inputFifoOverflowSamples == 0 &&
           statistics.inputFifoUnderflowSamples == 0 &&
           statistics.outputFifoOverflowSamples == 0 &&
           statistics.outputFifoUnderflowSamples == 0 &&
           pass.inputFifoSamples == expectedInputFifo &&
           pass.outputFifoSamples == expectedOutputFifo;
}

// 출력 맨 앞의 startup silence 구간이 정확히 0인지 검사한다.
bool validateStartupSilence(const PassResult& pass) {
    if (pass.startupSilenceSamples > pass.output.size()) {
        return false;
    }
    for (std::size_t index = 0;
         index < pass.startupSilenceSamples;
         ++index) {
        if (pass.output[index] != 0.0F) {
            return false;
        }
    }
    return true;
}

// Raw mono float32 진단 파일을 저장한다.
void writeFloatFile(
    const std::filesystem::path& path,
    const std::vector<float>& values) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot create float dump: " + path.string());
    }
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!stream) {
        throw std::runtime_error("Failed to write float dump: " + path.string());
    }
}

// WAV header의 16-bit little-endian 정수를 padding 없이 기록한다.
void writeLittleEndian16(std::ofstream& stream, std::uint16_t value) {
    const char bytes[2]{
        static_cast<char>(value & 0xFFU),
        static_cast<char>((value >> 8U) & 0xFFU)};
    stream.write(bytes, sizeof(bytes));
}

// WAV header의 32-bit little-endian 정수를 padding 없이 기록한다.
void writeLittleEndian32(std::ofstream& stream, std::uint32_t value) {
    const char bytes[4]{
        static_cast<char>(value & 0xFFU),
        static_cast<char>((value >> 8U) & 0xFFU),
        static_cast<char>((value >> 16U) & 0xFFU),
        static_cast<char>((value >> 24U) & 0xFFU)};
    stream.write(bytes, sizeof(bytes));
}

// 48 kHz mono float(-1~1) 파형을 일반 플레이어에서 들을 수 있는 PCM16 WAV로
// 저장한다. 진단 파일 작성은 테스트 완료 후 실행되며 실시간 경로가 아니다.
void writeMonoPcm16Wav(
    const std::filesystem::path& path,
    const std::vector<float>& values) {
    constexpr std::uint16_t channels = 1;
    constexpr std::uint16_t bitsPerSample = 16;
    constexpr std::uint16_t bytesPerSample = bitsPerSample / 8;
    constexpr std::uint32_t sampleRate = static_cast<std::uint32_t>(
        voice::StreamingResamplerFormat::kDeviceSampleRate);

    if (values.size() >
        std::numeric_limits<std::uint32_t>::max() / bytesPerSample) {
        throw std::runtime_error("WAV output is too large");
    }

    const std::uint32_t dataBytes =
        static_cast<std::uint32_t>(values.size() * bytesPerSample);
    const std::uint32_t riffBytes = 36U + dataBytes;
    const std::uint32_t byteRate =
        sampleRate * channels * bytesPerSample;
    const std::uint16_t blockAlign = channels * bytesPerSample;

    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot create WAV dump: " + path.string());
    }

    stream.write("RIFF", 4);
    writeLittleEndian32(stream, riffBytes);
    stream.write("WAVE", 4);
    stream.write("fmt ", 4);
    writeLittleEndian32(stream, 16U);
    writeLittleEndian16(stream, 1U);
    writeLittleEndian16(stream, channels);
    writeLittleEndian32(stream, sampleRate);
    writeLittleEndian32(stream, byteRate);
    writeLittleEndian16(stream, blockAlign);
    writeLittleEndian16(stream, bitsPerSample);
    stream.write("data", 4);
    writeLittleEndian32(stream, dataBytes);

    for (float value : values) {
        const float finiteValue = std::isfinite(value) ? value : 0.0F;
        const float clamped = std::clamp(finiteValue, -1.0F, 1.0F);
        const std::int16_t pcm = static_cast<std::int16_t>(
            std::lround(clamped * 32767.0F));
        writeLittleEndian16(stream, static_cast<std::uint16_t>(pcm));
    }

    if (!stream) {
        throw std::runtime_error("Failed to write WAV dump: " + path.string());
    }
}

// TimingSummary 한 줄을 mean/P50/P95/P99/max 순서로 출력한다.
void printTiming(const char* label, const TimingSummary& summary) {
    std::cout << label << " mean/P50/P95/P99/max: "
              << summary.mean << '/' << summary.p50 << '/'
              << summary.p95 << '/' << summary.p99 << '/'
              << summary.maximum << " ms\n";
}

// PASS/FAIL bool을 일관된 문자열로 변환한다.
const char* passText(bool passed) noexcept { return passed ? "PASS" : "FAIL"; }

}  // namespace

// 모든 mode를 실행하고 구조·수치·성능 조건을 평가하는 프로그램 진입점이다.
int main(int argc, char* argv[]) {
    try {
        const Options options = parseOptions(argc, argv);
        if (!std::filesystem::is_regular_file(options.modelPath)) {
            throw std::runtime_error(
                "GTCRN model not found: " + options.modelPath.string());
        }
        if (options.callbackFrames >
            voice::GtcrnStreamingPipeline::kMaximumCallbackFrames) {
            throw std::invalid_argument(
                "--callback-frames exceeds pipeline maximum 480");
        }

        // Raw 입력이 있으면 파일을 사용하고, 없으면 지정 길이의 합성 입력을
        // 생성한다.
        std::vector<float> input;
        if (!options.inputPath.empty()) {
            input = readFloatFile(options.inputPath);
        } else {
            constexpr std::size_t deviceRate =
                voice::StreamingResamplerFormat::kDeviceSampleRate;
            if (options.seconds >
                std::numeric_limits<std::size_t>::max() / deviceRate) {
                throw std::invalid_argument("--seconds is too large");
            }
            input = generateSyntheticInput(options.seconds * deviceRate);
        }
        if (!allFinite(input)) {
            throw std::runtime_error("Input contains NaN or Inf");
        }

        // 마지막 callback이 항상 고정 크기가 되도록 입력 끝을 0으로 채운다.
        const std::size_t originalInputSamples = input.size();
        const std::size_t endPaddingSamples = padToCallbackBoundary(
            input, options.callbackFrames);
        if (input.size() <
            voice::GtcrnStreamingPipeline::kDeviceFramesPerModelBlock * 2) {
            throw std::runtime_error(
                "Input must contain at least two GTCRN model blocks");
        }

        // 세 mode가 동일한 callback, thread 조건을 사용하게 만드는 공통 설정
        // 생성 함수다.
        auto makeConfiguration = [&](voice::GtcrnStreamingPipelineMode mode) {
            voice::GtcrnStreamingPipelineConfiguration configuration;
            configuration.callbackFrames = options.callbackFrames;
            configuration.onnxThreads = options.threads;
            configuration.mode = mode;
            return configuration;
        };

        // Resample-only 기준 pass다.
        PassResult resamplePass;
        {
            voice::GtcrnStreamingPipeline pipeline(
                options.modelPath,
                makeConfiguration(
                    voice::GtcrnStreamingPipelineMode::kResampleOnly));
            resamplePass = runPass(pipeline, input);
        }

        // STFT/ISTFT identity 기준 pass다.
        PassResult identityPass;
        {
            voice::GtcrnStreamingPipeline pipeline(
                options.modelPath,
                makeConfiguration(
                    voice::GtcrnStreamingPipelineMode::kIdentity));
            identityPass = runPass(pipeline, input);
        }

        // Enhance pipeline 한 객체를 warm-up 후 매 반복 reset하여 같은 결과가
        // 재현되는지 검사하고, 모든 반복의 timing을 한 통계로 합친다.
        PassResult enhanceFirstPass;
        TimingSamples enhanceAllTiming;
        double enhanceResetMaxError = 0.0;
        std::uint64_t enhanceDeadlineMisses = 0;
        bool enhanceAllStructuresPassed = true;
        bool enhanceAllFinite = true;

        {
            voice::GtcrnStreamingPipeline pipeline(
                options.modelPath,
                makeConfiguration(
                    voice::GtcrnStreamingPipelineMode::kEnhance));
            pipeline.warmUp(options.warmupFrames);

            for (std::size_t repetition = 0;
                 repetition < options.repetitions;
                 ++repetition) {
                pipeline.reset();
                PassResult pass = runPass(pipeline, input);

                if (repetition == 0) {
                    enhanceFirstPass = pass;
                } else {
                    const ErrorSummary resetError = compareValues(
                        enhanceFirstPass.output,
                        pass.output,
                        "Enhance reset reproducibility");
                    enhanceResetMaxError = std::max(
                        enhanceResetMaxError, resetError.maxAbsolute);
                }

                appendTiming(enhanceAllTiming, pass.timing);
                enhanceDeadlineMisses += pass.statistics.deadlineMisses;
                enhanceAllFinite = enhanceAllFinite && pass.allFinite;
                enhanceAllStructuresPassed =
                    enhanceAllStructuresPassed && validateStructure(
                        pass,
                        voice::GtcrnStreamingPipelineMode::kEnhance,
                        input.size(), options.callbackFrames);
            }
        }

        // Resampler FIR 지연은 down/up 각각 63 device samples이며, identity는
        // ISTFT의 causal 한 hop(768 device samples)이 추가된다.
        const std::size_t resampleOutputDelay =
            resamplePass.startupSilenceSamples +
            2 * voice::StreamingResamplerFormat::
                    kFilterGroupDelayDeviceSamples;
        const std::size_t identityOutputDelay =
            identityPass.startupSilenceSamples +
            voice::GtcrnStreamingPipeline::kDeviceFramesPerModelBlock +
            2 * voice::StreamingResamplerFormat::
                    kFilterGroupDelayDeviceSamples;

        const ErrorSummary resampleRoundTripError = compareWithOutputDelay(
            input, resamplePass.output, resampleOutputDelay);
        const ErrorSummary identityRoundTripError = compareWithOutputDelay(
            input, identityPass.output, identityOutputDelay);
        const double enhancementDifferenceRms = calculateDifferenceRms(
            identityPass.output, enhanceFirstPass.output);

        const bool resampleStructurePassed = validateStructure(
            resamplePass,
            voice::GtcrnStreamingPipelineMode::kResampleOnly,
            input.size(), options.callbackFrames);
        const bool identityStructurePassed = validateStructure(
            identityPass,
            voice::GtcrnStreamingPipelineMode::kIdentity,
            input.size(), options.callbackFrames);
        const bool startupSilencePassed =
            validateStartupSilence(resamplePass) &&
            validateStartupSilence(identityPass) &&
            validateStartupSilence(enhanceFirstPass);
        const bool roundTripPassed =
            resampleRoundTripError.rms <=
                options.roundTripRmsTolerance &&
            identityRoundTripError.rms <=
                options.roundTripRmsTolerance;
        const bool resetPassed =
            enhanceResetMaxError <= options.resetTolerance;
        const bool enhancementChangedSignal =
            enhancementDifferenceRms > kMinimumEnhancementDifferenceRms;
        const bool finitePassed =
            resamplePass.allFinite && identityPass.allFinite &&
            enhanceAllFinite;

        // Enhance mode의 실제 model frame과 callback 처리시간을 요약한다.
        const TimingSummary downTiming = summarizeTiming(
            enhanceAllTiming.downsample);
        const TimingSummary stftTiming = summarizeTiming(
            enhanceAllTiming.stft);
        const TimingSummary onnxTiming = summarizeTiming(
            enhanceAllTiming.onnx);
        const TimingSummary istftTiming = summarizeTiming(
            enhanceAllTiming.istft);
        const TimingSummary upTiming = summarizeTiming(
            enhanceAllTiming.upsample);
        const TimingSummary callbackTiming = summarizeTiming(
            enhanceAllTiming.callbackTotal);

        const double callbackBudgetMilliseconds =
            1000.0 * static_cast<double>(options.callbackFrames) /
            static_cast<double>(
                voice::StreamingResamplerFormat::kDeviceSampleRate);
        const std::size_t measuredCallbacks =
            enhanceAllTiming.callbackTotal.size();
        const double deadlineMissRatio =
            static_cast<double>(enhanceDeadlineMisses) /
            static_cast<double>(measuredCallbacks);
        const double callbackRtf =
            callbackTiming.mean / callbackBudgetMilliseconds;
        const bool timingPassed =
            callbackTiming.p99 <= callbackBudgetMilliseconds &&
            deadlineMissRatio <= kMaximumDeadlineMissRatio;

        if (!options.dumpDirectory.empty()) {
            std::filesystem::create_directories(options.dumpDirectory);

            writeFloatFile(
                options.dumpDirectory / "pipeline_input_48k.bin", input);
            writeFloatFile(
                options.dumpDirectory / "pipeline_resample_48k.bin",
                resamplePass.output);
            writeFloatFile(
                options.dumpDirectory / "pipeline_identity_48k.bin",
                identityPass.output);
            writeFloatFile(
                options.dumpDirectory / "pipeline_enhanced_48k.bin",
                enhanceFirstPass.output);

            writeMonoPcm16Wav(
                options.dumpDirectory / "pipeline_input_48k.wav", input);
            writeMonoPcm16Wav(
                options.dumpDirectory / "pipeline_resample_48k.wav",
                resamplePass.output);
            writeMonoPcm16Wav(
                options.dumpDirectory / "pipeline_identity_48k.wav",
                identityPass.output);
            writeMonoPcm16Wav(
                options.dumpDirectory / "pipeline_enhanced_48k.wav",
                enhanceFirstPass.output);
        }

        const auto& enhanceStatistics = enhanceFirstPass.statistics;
        std::cout << std::fixed << std::setprecision(6)
                  << "[GTCRN C++ Streaming Pipeline test]\n"
                  << "Model: " << std::filesystem::absolute(options.modelPath)
                  << '\n'
                  << "Format: 48000 Hz mono float -> 16000 Hz GTCRN -> "
                     "48000 Hz mono float\n"
                  << "Callback frames: " << options.callbackFrames << " ("
                  << callbackBudgetMilliseconds << " ms)\n"
                  << "Original/padded input samples: "
                  << originalInputSamples << '/' << input.size() << '\n'
                  << "End padding samples: " << endPaddingSamples << '\n'
                  << "Enhance repetitions: " << options.repetitions << '\n'
                  << "Measured callbacks: " << measuredCallbacks << '\n'
                  << "Startup silence: "
                  << enhanceFirstPass.startupSilenceSamples << " samples ("
                  << 1000.0 * enhanceFirstPass.startupSilenceSamples /
                         voice::StreamingResamplerFormat::kDeviceSampleRate
                  << " ms)\n"
                  << "Output delay used for comparison (resample/identity): "
                  << resampleOutputDelay << '/' << identityOutputDelay
                  << " samples\n"
                  << "Enhance first-pass counts "
                     "(callbacks/down/model/STFT/ONNX/up/output): "
                  << enhanceStatistics.callbacks << '/'
                  << enhanceStatistics.downsampledSamples << '/'
                  << enhanceStatistics.modelBlocks << '/'
                  << enhanceStatistics.stftFrames << '/'
                  << enhanceStatistics.onnxFrames << '/'
                  << enhanceStatistics.upsampledSamples << '/'
                  << enhanceStatistics.deviceOutputSamples << '\n'
                  << "Enhance ISTFT valid/startup blocks: "
                  << enhanceStatistics.validIstftBlocks << '/'
                  << enhanceStatistics.startupIstftBlocks << '\n'
                  << "Enhance FIFO remaining (input/output): "
                  << enhanceFirstPass.inputFifoSamples << '/'
                  << enhanceFirstPass.outputFifoSamples << '\n'
                  << "Enhance FIFO high-water (input/output): "
                  << enhanceStatistics.inputFifoHighWatermark << '/'
                  << enhanceStatistics.outputFifoHighWatermark << '\n'
                  << "Enhance FIFO overflow (input/output): "
                  << enhanceStatistics.inputFifoOverflowSamples << '/'
                  << enhanceStatistics.outputFifoOverflowSamples << '\n'
                  << "Enhance FIFO underflow (input/output): "
                  << enhanceStatistics.inputFifoUnderflowSamples << '/'
                  << enhanceStatistics.outputFifoUnderflowSamples << '\n';

        std::cout << std::scientific << std::setprecision(8)
                  << "Resample round-trip max/mean/RMS error: "
                  << resampleRoundTripError.maxAbsolute << '/'
                  << resampleRoundTripError.meanAbsolute << '/'
                  << resampleRoundTripError.rms << '\n'
                  << "Identity round-trip max/mean/RMS error: "
                  << identityRoundTripError.maxAbsolute << '/'
                  << identityRoundTripError.meanAbsolute << '/'
                  << identityRoundTripError.rms << '\n'
                  << "Enhance reset max error: "
                  << enhanceResetMaxError << '\n'
                  << "Identity/enhance waveform RMS difference: "
                  << enhancementDifferenceRms << '\n';

        std::cout << std::fixed << std::setprecision(4);
        printTiming("Downsample callback", downTiming);
        printTiming("STFT model-frame", stftTiming);
        printTiming("ONNX model-frame", onnxTiming);
        printTiming("ISTFT model-frame", istftTiming);
        printTiming("Upsample model-frame", upTiming);
        printTiming("Full callback", callbackTiming);
        std::cout << "Callback budget: " << callbackBudgetMilliseconds
                  << " ms\n"
                  << "Callback RTF: " << callbackRtf << '\n'
                  << "Deadline misses: " << enhanceDeadlineMisses << '/'
                  << measuredCallbacks << " ("
                  << deadlineMissRatio * 100.0 << "%)\n"
                  << "All output/state finite: "
                  << (finitePassed ? "yes" : "no") << "\n\n"
                  << "[Checks]\n"
                  << "Resample structure/counts: "
                  << passText(resampleStructurePassed) << '\n'
                  << "Identity structure/counts: "
                  << passText(identityStructurePassed) << '\n'
                  << "Enhance structure/counts: "
                  << passText(enhanceAllStructuresPassed) << '\n'
                  << "Startup silence: "
                  << passText(startupSilencePassed) << '\n'
                  << "Resample/identity round-trip: "
                  << passText(roundTripPassed) << '\n'
                  << "Enhance reset reproducibility: "
                  << passText(resetPassed) << '\n'
                  << "GTCRN changed waveform: "
                  << passText(enhancementChangedSignal) << '\n'
                  << "Callback timing: " << passText(timingPassed) << '\n'
                  << "Finite values: " << passText(finitePassed) << '\n';

        if (!options.dumpDirectory.empty()) {
            std::cout << "Diagnostic dumps: "
                      << std::filesystem::absolute(options.dumpDirectory)
                      << '\n';
        }

        const bool passed =
            resampleStructurePassed && identityStructurePassed &&
            enhanceAllStructuresPassed && startupSilencePassed &&
            roundTripPassed && resetPassed && enhancementChangedSignal &&
            timingPassed && finitePassed;

        if (!passed) {
            std::cerr << "GTCRN C++ Streaming Pipeline test failed.\n";
            return EXIT_FAILURE;
        }

        std::cout << "GTCRN C++ Streaming Pipeline test passed.\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
