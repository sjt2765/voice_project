#include "audio/framed_rnnoise_processor.h"
#include "audio/wasapi_exclusive_config.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <portaudio.h>

#ifndef VOICE_CALLBACK_FRAMES
#define VOICE_CALLBACK_FRAMES 128
#endif

namespace {

constexpr double kSampleRate = voice::audio::kSampleRate;
constexpr unsigned long kCallbackFrames = VOICE_CALLBACK_FRAMES;

struct AudioCallbackContext {
    voice::FramedRnnoiseProcessor* processor = nullptr;
    int inputChannels = 0;
    int outputChannels = 0;
};

struct CommandLineOptions {
    voice::ProcessingMode mode = voice::ProcessingMode::Rnnoise;
    int durationSeconds = 10;
    bool probeOnly = false;
};

CommandLineOptions parseCommandLine(int argc, char** argv) {
    CommandLineOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "raw") {
                options.mode = voice::ProcessingMode::RawBypass;
            } else if (mode == "framed") {
                options.mode = voice::ProcessingMode::FramedBypass;
            } else if (mode == "rnnoise") {
                options.mode = voice::ProcessingMode::Rnnoise;
            } else {
                throw std::invalid_argument("Unknown processing mode: " + mode);
            }
        } else if (argument == "--seconds" && i + 1 < argc) {
            options.durationSeconds = std::stoi(argv[++i]);
            if (options.durationSeconds < 1 || options.durationSeconds > 120) {
                throw std::invalid_argument("--seconds must be between 1 and 120");
            }
        } else if (argument == "--probe") {
            options.probeOnly = true;
        } else if (argument == "--help") {
            std::cout << "Usage: realtime_rnnoise_wasapi_[128|480] "
                         "[--mode raw|framed|rnnoise] [--seconds 1..120] [--probe]\n"
                         "  --probe  Check the exclusive device format without starting audio.\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + argument);
        }
    }

    return options;
}

static int audioCallback(const void* inputBuffer,
                         void* outputBuffer,
                         unsigned long framesPerBuffer,
                         const PaStreamCallbackTimeInfo*,
                         PaStreamCallbackFlags statusFlags,
                         void* userData)
{
    auto* context = static_cast<AudioCallbackContext*>(userData);
    context->processor->processPcm16(
        static_cast<const std::int16_t*>(inputBuffer),
        context->inputChannels,
        static_cast<std::int16_t*>(outputBuffer),
        context->outputChannels,
        framesPerBuffer,
        statusFlags);
    return paContinue;
}

double percentile(const std::vector<double>& sortedValues, double fraction) {
    if (sortedValues.empty()) {
        return 0.0;
    }
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(sortedValues.size() - 1));
    return sortedValues[index];
}

void printStatistics(const voice::FramedRnnoiseProcessor& processor,
                     double streamCpuLoad)
{
    const auto& statistics = processor.statistics();
    std::vector<double> timings(
        statistics.processingMicroseconds.begin(),
        statistics.processingMicroseconds.begin() + statistics.timingCount);
    std::sort(timings.begin(), timings.end());

    double average = 0.0;
    for (double timing : timings) {
        average += timing;
    }
    if (!timings.empty()) {
        average /= static_cast<double>(timings.size());
    }

    std::cout << "\n[Statistics]\n"
              << "Mode: " << voice::processingModeName(processor.mode()) << '\n'
              << "Callbacks: " << statistics.callbackCount << '\n'
              << "Processed audio samples: " << statistics.sampleCount << '\n'
              << "Processed 480-sample frames: " << statistics.processedFrameCount << '\n'
              << "PortAudio input overflow/underflow: "
              << statistics.inputOverflowCount << "/"
              << statistics.inputUnderflowCount << '\n'
              << "PortAudio output overflow/underflow: "
              << statistics.outputOverflowCount << "/"
              << statistics.outputUnderflowCount << '\n'
              << "Internal FIFO overflow/underflow: "
              << statistics.fifoOverflowCount << "/"
              << statistics.fifoUnderflowCount << '\n'
              << "PortAudio stream CPU load: " << streamCpuLoad * 100.0 << "%\n";

    if (!timings.empty()) {
        std::cout << std::fixed << std::setprecision(3)
                  << "Frame processing average: " << average << " us\n"
                  << "Frame processing P50: " << percentile(timings, 0.50) << " us\n"
                  << "Frame processing P95: " << percentile(timings, 0.95) << " us\n"
                  << "Frame processing P99: " << percentile(timings, 0.99) << " us\n"
                  << "Frame processing max: " << timings.back() << " us\n";
    }

    if (processor.mode() == voice::ProcessingMode::Rnnoise &&
        statistics.processedFrameCount > 0) {
        std::cout << "Average VAD probability: "
                  << statistics.vadSum /
                         static_cast<double>(statistics.processedFrameCount)
                  << '\n';
    }
}

int run(const CommandLineOptions& options) {
    PaError error = Pa_Initialize();
    if (error != paNoError) {
        std::cerr << "PortAudio initialization error: "
                  << Pa_GetErrorText(error) << std::endl;
        return 1;
    }

    PaStream* stream = nullptr;
    int result = 1;

    try {
        voice::FramedRnnoiseProcessor processor(options.mode);

        const PaHostApiIndex wasapiIndex =
            Pa_HostApiTypeIdToHostApiIndex(paWASAPI);
        if (wasapiIndex < 0) {
            throw std::runtime_error("WASAPI is not supported on this system");
        }

        const PaHostApiInfo* apiInfo = Pa_GetHostApiInfo(wasapiIndex);
        if (apiInfo == nullptr ||
            apiInfo->defaultInputDevice == paNoDevice ||
            apiInfo->defaultOutputDevice == paNoDevice) {
            throw std::runtime_error("WASAPI default input/output device is unavailable");
        }

        // 장치 전송 형식은 48kHz/16-bit PCM으로 통일한다. 출력은 2채널을 우선하고,
        // 모노 마이크처럼 장치 채널 수가 다른 경우 지원되는 2ch/1ch 조합을 선택한다.
        voice::audio::WasapiExclusiveConfiguration deviceConfiguration;
        std::string formatDiagnostic;
        if (!voice::audio::configureExclusivePcm16(
                apiInfo->defaultInputDevice,
                apiInfo->defaultOutputDevice,
                deviceConfiguration,
                formatDiagnostic)) {
            throw std::runtime_error(formatDiagnostic);
        }

        auto& inputParameters = deviceConfiguration.inputParameters;
        auto& outputParameters = deviceConfiguration.outputParameters;

        AudioCallbackContext callbackContext{
            &processor,
            inputParameters.channelCount,
            outputParameters.channelCount
        };

        if (options.probeOnly) {
            std::cout << "[Probe] Host API: " << apiInfo->name << '\n'
                      << "[Probe] Input device: "
                      << Pa_GetDeviceInfo(inputParameters.device)->name << '\n'
                      << "[Probe] Output device: "
                      << Pa_GetDeviceInfo(outputParameters.device)->name << '\n'
                      << "[Probe] Supported format: " << voice::audio::kSampleRate
                      << " Hz, 16-bit PCM, input=" << inputParameters.channelCount
                      << "ch, output=" << outputParameters.channelCount << "ch\n"
                      << "[Probe] No audio stream was started.\n";
            Pa_Terminate();
            return 0;
        }

        error = Pa_OpenStream(&stream,
                              &inputParameters,
                              &outputParameters,
                              kSampleRate,
                              kCallbackFrames,
                              paClipOff,
                              audioCallback,
                              &callbackContext);
        if (error != paNoError) {
            throw std::runtime_error(
                std::string("Failed to open WASAPI stream: ") + Pa_GetErrorText(error));
        }

        const PaStreamInfo* streamInfo = Pa_GetStreamInfo(stream);
        std::cout << "[System] Host API: " << apiInfo->name << '\n'
                  << "[System] Input device: "
                  << Pa_GetDeviceInfo(inputParameters.device)->name << '\n'
                  << "[System] Output device: "
                  << Pa_GetDeviceInfo(outputParameters.device)->name << '\n'
                  << "[System] Device format: " << voice::audio::kSampleRate
                  << " Hz, 16-bit PCM, input=" << inputParameters.channelCount
                  << "ch, output=" << outputParameters.channelCount << "ch\n"
                  << "[System] RNNoise processing format: "
                  << voice::audio::kSampleRate << " Hz, mono float\n"
                  << "[System] Mode: " << voice::processingModeName(options.mode) << '\n'
                  << "[System] Callback frames: " << kCallbackFrames << " ("
                  << kCallbackFrames * 1000.0 / kSampleRate << " ms)\n"
                  << "[System] RNNoise frames: "
                  << voice::RnnoiseEnhancer::kExpectedFrameSize << " (10 ms)\n";

        if (streamInfo != nullptr) {
            std::cout << "[System] Reported input latency: "
                      << streamInfo->inputLatency * 1000.0 << " ms\n"
                      << "[System] Reported output latency: "
                      << streamInfo->outputLatency * 1000.0 << " ms\n";
        }

        std::cout << "\nWear headphones before continuing. "
                     "The microphone signal will be sent to the output.\n"
                  << "Running for " << options.durationSeconds << " seconds...\n";

        error = Pa_StartStream(stream);
        if (error != paNoError) {
            throw std::runtime_error(
                std::string("Failed to start WASAPI stream: ") + Pa_GetErrorText(error));
        }

        Pa_Sleep(options.durationSeconds * 1000);

        error = Pa_StopStream(stream);
        if (error != paNoError) {
            throw std::runtime_error(
                std::string("Failed to stop WASAPI stream: ") + Pa_GetErrorText(error));
        }

        const double streamCpuLoad = Pa_GetStreamCpuLoad(stream);
        printStatistics(processor, streamCpuLoad);
        result = 0;
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << std::endl;
    }

    if (stream != nullptr) {
        if (Pa_IsStreamActive(stream) == 1) {
            Pa_AbortStream(stream);
        }
        Pa_CloseStream(stream);
    }
    Pa_Terminate();
    return result;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parseCommandLine(argc, argv));
    } catch (const std::exception& exception) {
        std::cerr << "Argument error: " << exception.what() << "\n"
                  << "Use --help for usage." << std::endl;
        return 1;
    }
}
