#include "audio/gtcrn_onnx_enhancer.h"
#include "audio/streaming_stft.h"

#include <algorithm>
#include <chrono>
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
#include <utility>
#include <vector>

namespace {

constexpr double kHopBudgetMilliseconds = 16.0;

struct Options {
    std::filesystem::path modelPath =
        "third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx";
    std::filesystem::path inputPath;
    std::filesystem::path stftReferencePath;
    std::filesystem::path identityReferencePath;
    std::filesystem::path enhancedReferencePath;
    std::filesystem::path dumpDirectory;
    std::size_t warmupFrames = 100;
    std::size_t repetitions = 10;
    int threads = 1;
    float spectralTolerance = 1.0e-4F;
    float waveformTolerance = 1.0e-4F;
    float resetTolerance = 1.0e-7F;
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

struct TimingSamples {
    std::vector<double> stft;
    std::vector<double> identityIstft;
    std::vector<double> onnx;
    std::vector<double> enhancedIstft;
    std::vector<double> pipelineTotal;
};

struct PassResult {
    std::vector<float> spectra;
    std::vector<float> identityWaveform;
    std::vector<float> enhancedWaveform;
    bool allFinite = true;
};

std::size_t parsePositiveSize(const std::string& text, const char* option) {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0) {
        throw std::invalid_argument(std::string(option) + " must be positive");
    }
    return static_cast<std::size_t>(value);
}

std::size_t parseNonnegativeSize(const std::string& text, const char* option) {
    if (!text.empty() && text.front() == '-') {
        throw std::invalid_argument(
            std::string(option) + " must be zero or greater");
    }
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument(
            std::string(option) + " must be zero or greater");
    }
    return static_cast<std::size_t>(value);
}

float parseNonnegativeFloat(const std::string& text, const char* option) {
    std::size_t consumed = 0;
    const float value = std::stof(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value) || value < 0.0F) {
        throw std::invalid_argument(
            std::string(option) + " must be finite and zero or greater");
    }
    return value;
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
        } else if (argument == "--stft-reference") {
            options.stftReferencePath = requireValue("--stft-reference");
        } else if (argument == "--identity-reference") {
            options.identityReferencePath =
                requireValue("--identity-reference");
        } else if (argument == "--enhanced-reference") {
            options.enhancedReferencePath =
                requireValue("--enhanced-reference");
        } else if (argument == "--dump-dir") {
            options.dumpDirectory = requireValue("--dump-dir");
        } else if (argument == "--warmup-frames") {
            options.warmupFrames = parseNonnegativeSize(
                requireValue("--warmup-frames"), "--warmup-frames");
        } else if (argument == "--repetitions") {
            options.repetitions = parsePositiveSize(
                requireValue("--repetitions"), "--repetitions");
        } else if (argument == "--threads") {
            options.threads = static_cast<int>(parsePositiveSize(
                requireValue("--threads"), "--threads"));
        } else if (argument == "--spectral-tolerance") {
            options.spectralTolerance = parseNonnegativeFloat(
                requireValue("--spectral-tolerance"),
                "--spectral-tolerance");
        } else if (argument == "--waveform-tolerance") {
            options.waveformTolerance = parseNonnegativeFloat(
                requireValue("--waveform-tolerance"),
                "--waveform-tolerance");
        } else if (argument == "--reset-tolerance") {
            options.resetTolerance = parseNonnegativeFloat(
                requireValue("--reset-tolerance"), "--reset-tolerance");
        } else if (argument == "--help") {
            std::cout
                << "Usage: gtcrn_streaming_stft_test --input PATH [options]\n"
                << "  --input PATH               Raw mono float32 waveform\n"
                << "  --model PATH               GTCRN ONNX model\n"
                << "  --stft-reference PATH      Python frame-major spectra\n"
                << "  --identity-reference PATH  Python identity waveform\n"
                << "  --enhanced-reference PATH  Python GTCRN waveform\n"
                << "  --dump-dir PATH            Write the three C++ results\n"
                << "  --warmup-frames N          ONNX warm-up count (default 100)\n"
                << "  --repetitions N            Measured passes (default 10)\n"
                << "  --threads N                ONNX CPU threads (default 1)\n"
                << "  --spectral-tolerance X     STFT max error (default 1e-4)\n"
                << "  --waveform-tolerance X     Waveform max error (default 1e-4)\n"
                << "  --reset-tolerance X        Repetition max error (default 1e-7)\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }

    if (options.inputPath.empty()) {
        throw std::invalid_argument("--input is required");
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

ErrorSummary compareValues(
    const std::vector<float>& reference,
    const std::vector<float>& candidate,
    const char* label) {
    if (reference.size() != candidate.size()) {
        throw std::runtime_error(
            std::string(label) + " value count mismatch: reference=" +
            std::to_string(reference.size()) + ", C++=" +
            std::to_string(candidate.size()));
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

TimingSummary summarize(const std::vector<double>& values) {
    TimingSummary result;
    result.mean = std::accumulate(values.begin(), values.end(), 0.0) /
                  static_cast<double>(values.size());
    result.p50 = percentile(values, 0.50);
    result.p95 = percentile(values, 0.95);
    result.p99 = percentile(values, 0.99);
    result.maximum = *std::max_element(values.begin(), values.end());
    return result;
}

PassResult runPass(
    const std::vector<float>& paddedInput,
    std::size_t originalSampleCount,
    voice::StreamingStft& stft,
    voice::StreamingIstft& identityIstft,
    voice::StreamingIstft& enhancedIstft,
    voice::GtcrnOnnxEnhancer& enhancer,
    TimingSamples& timings) {
    constexpr std::size_t hopSize = voice::StreamingStftFormat::kHopSize;
    constexpr std::size_t spectrumValues =
        voice::StreamingStftFormat::kSpectrumValueCount;

    stft.reset();
    identityIstft.reset();
    enhancedIstft.reset();
    enhancer.reset();

    const std::size_t frameCount = paddedInput.size() / hopSize;
    PassResult result;
    result.spectra.reserve(frameCount * spectrumValues);
    result.identityWaveform.reserve(paddedInput.size());
    result.enhancedWaveform.reserve(paddedInput.size());

    for (std::size_t frame = 0; frame < frameCount; ++frame) {
        voice::StreamingAudioBlock inputBlock{};
        std::copy_n(
            paddedInput.data() + frame * hopSize,
            hopSize,
            inputBlock.begin());

        const auto stftStart = std::chrono::steady_clock::now();
        const auto& spectrum = stft.processBlock(inputBlock);
        const auto stftFinish = std::chrono::steady_clock::now();
        const double stftMilliseconds =
            std::chrono::duration<double, std::milli>(
                stftFinish - stftStart).count();
        timings.stft.push_back(stftMilliseconds);
        append(result.spectra, spectrum.data(), spectrum.size());

        voice::StreamingAudioBlock identityBlock{};
        const auto identityStart = std::chrono::steady_clock::now();
        const bool identityReady =
            identityIstft.processFrame(spectrum, identityBlock);
        const auto identityFinish = std::chrono::steady_clock::now();
        timings.identityIstft.push_back(
            std::chrono::duration<double, std::milli>(
                identityFinish - identityStart).count());
        if (identityReady) {
            append(
                result.identityWaveform,
                identityBlock.data(),
                identityBlock.size());
        }

        const auto& enhancedSpectrum = enhancer.processFrame(spectrum);
        const double onnxMilliseconds = enhancer.lastInferenceMilliseconds();
        timings.onnx.push_back(onnxMilliseconds);

        voice::StreamingAudioBlock enhancedBlock{};
        const auto enhancedIstftStart = std::chrono::steady_clock::now();
        const bool enhancedReady =
            enhancedIstft.processFrame(enhancedSpectrum, enhancedBlock);
        const auto enhancedIstftFinish = std::chrono::steady_clock::now();
        const double enhancedIstftMilliseconds =
            std::chrono::duration<double, std::milli>(
                enhancedIstftFinish - enhancedIstftStart).count();
        timings.enhancedIstft.push_back(enhancedIstftMilliseconds);
        timings.pipelineTotal.push_back(
            stftMilliseconds + onnxMilliseconds + enhancedIstftMilliseconds);
        if (enhancedReady) {
            append(
                result.enhancedWaveform,
                enhancedBlock.data(),
                enhancedBlock.size());
        }
    }

    voice::StreamingAudioBlock identityTail{};
    voice::StreamingAudioBlock enhancedTail{};
    if (!identityIstft.flushTail(identityTail) ||
        !enhancedIstft.flushTail(enhancedTail)) {
        throw std::runtime_error("ISTFT tail was unavailable after processing");
    }
    append(
        result.identityWaveform,
        identityTail.data(),
        identityTail.size());
    append(
        result.enhancedWaveform,
        enhancedTail.data(),
        enhancedTail.size());

    if (result.identityWaveform.size() != paddedInput.size() ||
        result.enhancedWaveform.size() != paddedInput.size()) {
        throw std::runtime_error("Streaming output length mismatch before trim");
    }
    result.identityWaveform.resize(originalSampleCount);
    result.enhancedWaveform.resize(originalSampleCount);

    result.allFinite =
        stft.stateIsFinite() && identityIstft.stateIsFinite() &&
        enhancedIstft.stateIsFinite() && enhancer.stateIsFinite() &&
        allFinite(result.spectra) && allFinite(result.identityWaveform) &&
        allFinite(result.enhancedWaveform);
    return result;
}

void printError(const char* label, const ErrorSummary& error) {
    std::cout << label << " max/mean/RMS: "
              << error.maxAbsolute << '/'
              << error.meanAbsolute << '/'
              << error.rms << '\n';
}

void printTiming(const char* label, const TimingSummary& timing) {
    std::cout << label << " mean/P50/P95/P99/max: "
              << timing.mean << '/' << timing.p50 << '/'
              << timing.p95 << '/' << timing.p99 << '/'
              << timing.maximum << " ms\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parseOptions(argc, argv);
        if (!std::filesystem::is_regular_file(options.inputPath)) {
            throw std::runtime_error(
                "Input waveform not found: " + options.inputPath.string());
        }
        if (!std::filesystem::is_regular_file(options.modelPath)) {
            throw std::runtime_error(
                "ONNX model not found: " + options.modelPath.string());
        }

        const std::vector<float> input = readFloatFile(options.inputPath);
        if (input.empty()) {
            throw std::runtime_error("Input waveform is empty");
        }
        if (!allFinite(input)) {
            throw std::runtime_error("Input waveform contains NaN or Inf");
        }

        constexpr std::size_t hopSize = voice::StreamingStftFormat::kHopSize;
        const std::size_t frameCount = (input.size() + hopSize - 1) / hopSize;
        std::vector<float> paddedInput(frameCount * hopSize, 0.0F);
        std::copy(input.begin(), input.end(), paddedInput.begin());

        voice::StreamingStft stft;
        voice::StreamingIstft identityIstft;
        voice::StreamingIstft enhancedIstft;
        voice::GtcrnOnnxEnhancer enhancer(options.modelPath, options.threads);

        voice::StreamingAudioBlock firstBlock{};
        std::copy_n(paddedInput.data(), hopSize, firstBlock.begin());
        const auto& firstSpectrum = stft.processBlock(firstBlock);
        enhancer.warmUp(firstSpectrum, options.warmupFrames);
        stft.reset();

        TimingSamples timings;
        const std::size_t measuredFrames = frameCount * options.repetitions;
        timings.stft.reserve(measuredFrames);
        timings.identityIstft.reserve(measuredFrames);
        timings.onnx.reserve(measuredFrames);
        timings.enhancedIstft.reserve(measuredFrames);
        timings.pipelineTotal.reserve(measuredFrames);

        PassResult firstPass;
        ErrorSummary resetSpectralError;
        ErrorSummary resetIdentityError;
        ErrorSummary resetEnhancedError;
        bool allPassesFinite = true;

        for (std::size_t repetition = 0;
             repetition < options.repetitions;
             ++repetition) {
            PassResult result = runPass(
                paddedInput,
                input.size(),
                stft,
                identityIstft,
                enhancedIstft,
                enhancer,
                timings);
            allPassesFinite = allPassesFinite && result.allFinite;

            if (repetition == 0) {
                firstPass = std::move(result);
            } else {
                const ErrorSummary spectrumError = compareValues(
                    firstPass.spectra, result.spectra,
                    "reset spectrum reproducibility");
                const ErrorSummary identityError = compareValues(
                    firstPass.identityWaveform, result.identityWaveform,
                    "reset identity reproducibility");
                const ErrorSummary enhancedError = compareValues(
                    firstPass.enhancedWaveform, result.enhancedWaveform,
                    "reset enhanced reproducibility");
                resetSpectralError.maxAbsolute = std::max(
                    resetSpectralError.maxAbsolute,
                    spectrumError.maxAbsolute);
                resetIdentityError.maxAbsolute = std::max(
                    resetIdentityError.maxAbsolute,
                    identityError.maxAbsolute);
                resetEnhancedError.maxAbsolute = std::max(
                    resetEnhancedError.maxAbsolute,
                    enhancedError.maxAbsolute);
            }
        }

        const ErrorSummary identityInputError = compareValues(
            input, firstPass.identityWaveform, "identity/input");

        bool referencesPassed = true;
        bool hasStftReference = !options.stftReferencePath.empty();
        bool hasIdentityReference = !options.identityReferencePath.empty();
        bool hasEnhancedReference = !options.enhancedReferencePath.empty();
        ErrorSummary stftReferenceError;
        ErrorSummary identityReferenceError;
        ErrorSummary enhancedReferenceError;

        if (hasStftReference) {
            stftReferenceError = compareValues(
                readFloatFile(options.stftReferencePath),
                firstPass.spectra,
                "Python/C++ STFT");
            referencesPassed = referencesPassed &&
                stftReferenceError.maxAbsolute <= options.spectralTolerance;
        }
        if (hasIdentityReference) {
            identityReferenceError = compareValues(
                readFloatFile(options.identityReferencePath),
                firstPass.identityWaveform,
                "Python/C++ identity waveform");
            referencesPassed = referencesPassed &&
                identityReferenceError.maxAbsolute <= options.waveformTolerance;
        }
        if (hasEnhancedReference) {
            enhancedReferenceError = compareValues(
                readFloatFile(options.enhancedReferencePath),
                firstPass.enhancedWaveform,
                "Python/C++ enhanced waveform");
            referencesPassed = referencesPassed &&
                enhancedReferenceError.maxAbsolute <= options.waveformTolerance;
        }

        if (!options.dumpDirectory.empty()) {
            std::filesystem::create_directories(options.dumpDirectory);
            writeFloatFile(
                options.dumpDirectory / "cpp_streaming_stft.bin",
                firstPass.spectra);
            writeFloatFile(
                options.dumpDirectory / "cpp_identity_waveform.bin",
                firstPass.identityWaveform);
            writeFloatFile(
                options.dumpDirectory / "cpp_enhanced_waveform.bin",
                firstPass.enhancedWaveform);
        }

        const TimingSummary stftTiming = summarize(timings.stft);
        const TimingSummary identityIstftTiming =
            summarize(timings.identityIstft);
        const TimingSummary onnxTiming = summarize(timings.onnx);
        const TimingSummary enhancedIstftTiming =
            summarize(timings.enhancedIstft);
        const TimingSummary pipelineTiming = summarize(timings.pipelineTotal);
        const std::size_t deadlineMisses = static_cast<std::size_t>(
            std::count_if(
                timings.pipelineTotal.begin(),
                timings.pipelineTotal.end(),
                [](double value) {
                    return value > kHopBudgetMilliseconds;
                }));

        const double resetMax = std::max(
            {resetSpectralError.maxAbsolute,
             resetIdentityError.maxAbsolute,
             resetEnhancedError.maxAbsolute});
        const bool identityPassed =
            identityInputError.maxAbsolute <= options.waveformTolerance;
        const bool resetPassed = resetMax <= options.resetTolerance;
        const bool deadlinePassed =
            pipelineTiming.p99 < kHopBudgetMilliseconds;
        const bool passed =
            allPassesFinite && identityPassed && resetPassed &&
            referencesPassed && deadlinePassed;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[GTCRN C++ Streaming STFT/ISTFT test]\n";
        std::cout << "Input samples: " << input.size() << '\n';
        std::cout << "End padding samples: "
                  << paddedInput.size() - input.size() << '\n';
        std::cout << "Frames per pass: " << frameCount << '\n';
        std::cout << "Measured frames: " << measuredFrames << '\n';
        std::cout << "Format: 16000 Hz, FFT=512, hop=256, sqrt-Hann\n";
        std::cout << "Spectrum shape: (1, 257, 1, 2)\n";
        printTiming("STFT", stftTiming);
        printTiming("Identity ISTFT", identityIstftTiming);
        printTiming("ONNX", onnxTiming);
        printTiming("Enhanced ISTFT", enhancedIstftTiming);
        printTiming("Production pipeline", pipelineTiming);
        std::cout << "Hop budget: " << kHopBudgetMilliseconds << " ms\n";
        std::cout << "Pipeline RTF: "
                  << pipelineTiming.mean / kHopBudgetMilliseconds << '\n';
        std::cout << "Deadline misses: " << deadlineMisses << '/'
                  << measuredFrames << '\n';
        std::cout << "All output/state finite: "
                  << (allPassesFinite ? "yes" : "no") << '\n';

        std::cout << std::scientific << std::setprecision(8);
        printError("Identity input/C++", identityInputError);
        std::cout << "Reset reproducibility max error: " << resetMax << '\n';
        if (hasStftReference) {
            printError("Python/C++ STFT", stftReferenceError);
        } else {
            std::cout << "Python STFT reference: not supplied\n";
        }
        if (hasIdentityReference) {
            printError("Python/C++ identity", identityReferenceError);
        } else {
            std::cout << "Python identity reference: not supplied\n";
        }
        if (hasEnhancedReference) {
            printError("Python/C++ enhanced", enhancedReferenceError);
        } else {
            std::cout << "Python enhanced reference: not supplied\n";
        }
        std::cout << "Allowed spectral/waveform/reset max error: "
                  << options.spectralTolerance << '/'
                  << options.waveformTolerance << '/'
                  << options.resetTolerance << '\n';

        if (!options.dumpDirectory.empty()) {
            std::cout << "C++ dumps: "
                      << std::filesystem::absolute(options.dumpDirectory)
                      << '\n';
        }

        if (deadlineMisses > 0) {
            std::cout
                << "Warning: at least one frame exceeded the 16 ms budget; "
                << "inspect P99 and maximum.\n";
        }

        if (passed) {
            std::cout << "GTCRN C++ Streaming STFT/ISTFT test passed.\n";
            return 0;
        }

        std::cerr << "GTCRN C++ Streaming STFT/ISTFT test failed.\n";
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "GTCRN C++ Streaming STFT/ISTFT error: "
                  << exception.what() << '\n';
        return 1;
    }
}
