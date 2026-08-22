#include "audio/gtcrn_onnx_enhancer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kHopBudgetMilliseconds = 16.0;

struct Options {
    std::filesystem::path modelPath =
        "third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx";
    std::filesystem::path inputPath;
    std::filesystem::path referencePath;
    std::filesystem::path dumpPath;
    std::size_t frames = 64;
    std::size_t warmupFrames = 100;
    std::size_t repetitions = 10;
    int threads = 1;
    float tolerance = 1.0e-5F;
    bool framesWereSpecified = false;
};

std::size_t parsePositiveSize(const std::string& text, const char* option) {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0) {
        throw std::invalid_argument(std::string(option) + " must be positive");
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

        if (argument == "--model") {
            options.modelPath = requireValue("--model");
        } else if (argument == "--input") {
            options.inputPath = requireValue("--input");
        } else if (argument == "--reference") {
            options.referencePath = requireValue("--reference");
        } else if (argument == "--dump") {
            options.dumpPath = requireValue("--dump");
        } else if (argument == "--frames") {
            options.frames = parsePositiveSize(
                requireValue("--frames"), "--frames");
            options.framesWereSpecified = true;
        } else if (argument == "--warmup-frames") {
            const std::string value = requireValue("--warmup-frames");
            std::size_t consumed = 0;
            options.warmupFrames = static_cast<std::size_t>(
                std::stoull(value, &consumed));
            if (consumed != value.size()) {
                throw std::invalid_argument(
                    "--warmup-frames must be zero or greater");
            }
        } else if (argument == "--repetitions") {
            options.repetitions = parsePositiveSize(
                requireValue("--repetitions"), "--repetitions");
        } else if (argument == "--threads") {
            options.threads = static_cast<int>(parsePositiveSize(
                requireValue("--threads"), "--threads"));
        } else if (argument == "--tolerance") {
            options.tolerance = std::stof(requireValue("--tolerance"));
            if (!(options.tolerance >= 0.0F) ||
                !std::isfinite(options.tolerance)) {
                throw std::invalid_argument(
                    "--tolerance must be finite and zero or greater");
            }
        } else if (argument == "--help") {
            std::cout
                << "Usage: gtcrn_onnx_offline_test [options]\n"
                << "  --model PATH          GTCRN ONNX model\n"
                << "  --input PATH          Raw float32 spectral input frames\n"
                << "  --reference PATH      Raw Python output and final caches\n"
                << "  --dump PATH           Write C++ output and final caches\n"
                << "  --frames N            Synthetic frame count (default 64)\n"
                << "  --warmup-frames N     Untimed warm-up count (default 100)\n"
                << "  --repetitions N       Measured repetitions (default 10)\n"
                << "  --threads N           ONNX CPU intra-op threads (default 1)\n"
                << "  --tolerance VALUE     Max Python/C++ error (default 1e-5)\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }
    return options;
}

std::vector<float> readFloatFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open float file: " + path.string());
    }

    const std::streamoff byteCount = stream.tellg();
    if (byteCount < 0 ||
        byteCount % static_cast<std::streamoff>(sizeof(float)) != 0) {
        throw std::runtime_error(
            "Float file size is invalid: " + path.string());
    }

    std::vector<float> values(
        static_cast<std::size_t>(byteCount) / sizeof(float));
    stream.seekg(0, std::ios::beg);
    if (!values.empty()) {
        stream.read(
            reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(byteCount));
    }
    if (!stream) {
        throw std::runtime_error("Failed to read float file: " + path.string());
    }
    return values;
}

void writeFloatFile(
    const std::filesystem::path& path,
    const std::vector<float>& values) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot create float file: " + path.string());
    }
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!stream) {
        throw std::runtime_error("Failed to write float file: " + path.string());
    }
}

std::vector<float> makeSyntheticInput(std::size_t frames) {
    std::vector<float> input(
        frames * voice::GtcrnOnnxEnhancer::kSpectrumValueCount);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        for (std::size_t bin = 0;
             bin < voice::GtcrnOnnxEnhancer::kFrequencyBins;
             ++bin) {
            const double phase = static_cast<double>((frame + 1) * (bin + 1));
            const std::size_t offset =
                frame * voice::GtcrnOnnxEnhancer::kSpectrumValueCount +
                bin * 2;
            input[offset] = static_cast<float>(0.05 * std::sin(phase * 0.013));
            input[offset + 1] =
                static_cast<float>(0.05 * std::cos(phase * 0.017));
        }
    }
    return input;
}

double percentile(std::vector<double> values, double probability) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot calculate an empty percentile");
    }
    std::sort(values.begin(), values.end());
    const double position = probability * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

struct ErrorSummary {
    double maxAbsolute = 0.0;
    double meanAbsolute = 0.0;
    double rms = 0.0;
};

ErrorSummary compareValues(
    const std::vector<float>& reference,
    const std::vector<float>& candidate) {
    if (reference.size() != candidate.size()) {
        throw std::runtime_error(
            "Reference value count does not match the C++ result");
    }

    ErrorSummary summary;
    long double absoluteSum = 0.0;
    long double squaredSum = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        const double difference =
            static_cast<double>(reference[index]) - candidate[index];
        const double absolute = std::abs(difference);
        summary.maxAbsolute = std::max(summary.maxAbsolute, absolute);
        absoluteSum += absolute;
        squaredSum += difference * difference;
    }
    if (!reference.empty()) {
        summary.meanAbsolute =
            static_cast<double>(absoluteSum / reference.size());
        summary.rms = std::sqrt(
            static_cast<double>(squaredSum / reference.size()));
    }
    return summary;
}

bool allFinite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

void append(
    std::vector<float>& destination,
    const float* begin,
    std::size_t count) {
    destination.insert(destination.end(), begin, begin + count);
}

void append(
    std::vector<float>& destination,
    const std::vector<float>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        Options options = parseOptions(argc, argv);

        if (!std::filesystem::is_regular_file(options.modelPath)) {
            throw std::runtime_error(
                "ONNX model not found: " + options.modelPath.string());
        }

        std::vector<float> inputs;
        if (options.inputPath.empty()) {
            inputs = makeSyntheticInput(options.frames);
        } else {
            inputs = readFloatFile(options.inputPath);
            if (inputs.empty() ||
                inputs.size() %
                    voice::GtcrnOnnxEnhancer::kSpectrumValueCount != 0) {
                throw std::runtime_error(
                    "Input file must contain complete GTCRN spectrum frames");
            }
            const std::size_t inputFrames =
                inputs.size() /
                voice::GtcrnOnnxEnhancer::kSpectrumValueCount;
            if (options.framesWereSpecified && inputFrames != options.frames) {
                throw std::runtime_error(
                    "--frames does not match the input file frame count");
            }
            options.frames = inputFrames;
        }

        voice::GtcrnOnnxEnhancer enhancer(options.modelPath, options.threads);

        voice::GtcrnOnnxEnhancer::SpectrumFrame firstFrame{};
        std::copy_n(inputs.data(), firstFrame.size(), firstFrame.begin());
        enhancer.warmUp(firstFrame, options.warmupFrames);

        std::vector<double> frameTimes;
        frameTimes.reserve(options.frames * options.repetitions);

        const std::size_t resultValueCount =
            options.frames * voice::GtcrnOnnxEnhancer::kSpectrumValueCount +
            voice::GtcrnOnnxEnhancer::kConvCacheValueCount +
            voice::GtcrnOnnxEnhancer::kTraCacheValueCount +
            voice::GtcrnOnnxEnhancer::kInterCacheValueCount;
        std::vector<float> firstPassResult;
        firstPassResult.reserve(resultValueCount);

        std::vector<float> firstPassConv;
        std::vector<float> firstPassTra;
        std::vector<float> firstPassInter;

        for (std::size_t repetition = 0;
             repetition < options.repetitions;
             ++repetition) {
            enhancer.reset();

            for (std::size_t frame = 0; frame < options.frames; ++frame) {
                voice::GtcrnOnnxEnhancer::SpectrumFrame inputFrame{};
                const float* inputBegin =
                    inputs.data() +
                    frame * voice::GtcrnOnnxEnhancer::kSpectrumValueCount;
                std::copy_n(
                    inputBegin, inputFrame.size(), inputFrame.begin());

                const auto& output = enhancer.processFrame(inputFrame);
                frameTimes.push_back(enhancer.lastInferenceMilliseconds());
                if (repetition == 0) {
                    append(firstPassResult, output.data(), output.size());
                }
            }

            if (repetition == 0) {
                firstPassConv = enhancer.convCache();
                firstPassTra = enhancer.traCache();
                firstPassInter = enhancer.interCache();
            }
        }

        append(firstPassResult, firstPassConv);
        append(firstPassResult, firstPassTra);
        append(firstPassResult, firstPassInter);

        if (firstPassResult.size() != resultValueCount) {
            throw std::runtime_error("Internal result packing size mismatch");
        }

        if (!options.dumpPath.empty()) {
            writeFloatFile(options.dumpPath, firstPassResult);
        }

        const double total = std::accumulate(
            frameTimes.begin(), frameTimes.end(), 0.0);
        const double mean = total / static_cast<double>(frameTimes.size());
        const double p50 = percentile(frameTimes, 0.50);
        const double p95 = percentile(frameTimes, 0.95);
        const double p99 = percentile(frameTimes, 0.99);
        const double maximum =
            *std::max_element(frameTimes.begin(), frameTimes.end());
        const std::size_t deadlineMisses = static_cast<std::size_t>(
            std::count_if(frameTimes.begin(), frameTimes.end(), [](double value) {
                return value > kHopBudgetMilliseconds;
            }));

        bool referencePassed = true;
        ErrorSummary referenceError;
        if (!options.referencePath.empty()) {
            const std::vector<float> reference =
                readFloatFile(options.referencePath);
            referenceError = compareValues(reference, firstPassResult);
            referencePassed =
                referenceError.maxAbsolute <= options.tolerance;
        }

        const bool finite =
            allFinite(firstPassResult) && enhancer.stateIsFinite();
        const bool deadlinePassed = p99 < kHopBudgetMilliseconds;
        const bool passed = finite && deadlinePassed && referencePassed;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[GTCRN C++ ONNX offline frame test]\n";
        std::cout << "Model: " << std::filesystem::absolute(options.modelPath)
                  << '\n';
        std::cout << "CPU threads: " << options.threads << '\n';
        std::cout << "Frames per pass: " << options.frames << '\n';
        std::cout << "Measured frames: " << frameTimes.size() << '\n';
        std::cout << "Input/output shape: (1, 257, 1, 2)\n";
        std::cout << "Model frame mean/P50/P95/P99/max: "
                  << mean << '/' << p50 << '/' << p95 << '/' << p99 << '/'
                  << maximum << " ms\n";
        std::cout << "Hop budget: " << kHopBudgetMilliseconds << " ms\n";
        std::cout << "RTF: " << mean / kHopBudgetMilliseconds << '\n';
        std::cout << "Deadline misses: " << deadlineMisses << '/'
                  << frameTimes.size() << '\n';
        std::cout << "Output/cache finite: " << (finite ? "yes" : "no")
                  << '\n';

        if (!options.referencePath.empty()) {
            std::cout << std::scientific << std::setprecision(8);
            std::cout << "Python/C++ max/mean/RMS error: "
                      << referenceError.maxAbsolute << '/'
                      << referenceError.meanAbsolute << '/'
                      << referenceError.rms << '\n';
            std::cout << "Allowed max error: " << options.tolerance << '\n';
        } else {
            std::cout
                << "Python reference: not supplied (runtime smoke test only)\n";
        }

        if (!options.dumpPath.empty()) {
            std::cout << "C++ result dump: "
                      << std::filesystem::absolute(options.dumpPath) << '\n';
        }

        if (passed) {
            std::cout << "GTCRN C++ ONNX offline frame test passed.\n";
            return 0;
        }

        std::cerr << "GTCRN C++ ONNX offline frame test failed.\n";
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "GTCRN C++ ONNX error: " << exception.what() << '\n';
        return 1;
    }
}
