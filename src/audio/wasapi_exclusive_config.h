#pragma once

#include "audio/audio_format.h"

#include <array>
#include <sstream>
#include <string>

#include <pa_win_wasapi.h>
#include <portaudio.h>

namespace voice::audio {

struct WasapiExclusiveConfiguration {
    PaWasapiStreamInfo inputWasapiInfo{};
    PaWasapiStreamInfo outputWasapiInfo{};
    PaStreamParameters inputParameters{};
    PaStreamParameters outputParameters{};
};

inline PaWasapiStreamInfo makeExclusiveWasapiInfo() noexcept {
    PaWasapiStreamInfo info{};
    info.size = sizeof(PaWasapiStreamInfo);
    info.hostApiType = paWASAPI;
    info.version = 1;
    info.flags = paWinWasapiExclusive |
                 paWinWasapiThreadPriority |
                 paWinWasapiExplicitSampleFormat;
    info.threadPriority = eThreadPriorityProAudio;
    info.streamCategory = eAudioCategoryOther;
    info.streamOption = eStreamOptionNone;
    return info;
}

// 48kHz/PCM16은 고정하고 장치 채널 수만 2채널 우선, 모노 대체 순서로 검사한다.
// 이 방식으로 스테레오 출력 장치와 모노 마이크도 같은 full-duplex 스트림에서 쓸 수 있다.
inline bool configureExclusivePcm16(PaDeviceIndex inputDevice,
                                    PaDeviceIndex outputDevice,
                                    WasapiExclusiveConfiguration& configuration,
                                    std::string& diagnostic)
{
    const PaDeviceInfo* inputInfo = Pa_GetDeviceInfo(inputDevice);
    const PaDeviceInfo* outputInfo = Pa_GetDeviceInfo(outputDevice);
    if (inputInfo == nullptr || outputInfo == nullptr) {
        diagnostic = "Failed to query the selected input/output device information.";
        return false;
    }

    configuration.inputWasapiInfo = makeExclusiveWasapiInfo();
    configuration.outputWasapiInfo = makeExclusiveWasapiInfo();

    const std::array<int, 2> inputCandidates{
        kPreferredInputChannels,
        1
    };
    const std::array<int, 2> outputCandidates{
        kPreferredOutputChannels,
        1
    };

    std::ostringstream attempts;
    for (std::size_t inputIndex = 0; inputIndex < inputCandidates.size(); ++inputIndex) {
        const int inputChannels = inputCandidates[inputIndex];
        if (inputChannels > inputInfo->maxInputChannels ||
            (inputIndex > 0 && inputChannels == inputCandidates[inputIndex - 1])) {
            continue;
        }

        for (std::size_t outputIndex = 0; outputIndex < outputCandidates.size(); ++outputIndex) {
            const int outputChannels = outputCandidates[outputIndex];
            if (outputChannels > outputInfo->maxOutputChannels ||
                (outputIndex > 0 && outputChannels == outputCandidates[outputIndex - 1])) {
                continue;
            }

            configuration.inputParameters = {};
            configuration.inputParameters.device = inputDevice;
            configuration.inputParameters.channelCount = inputChannels;
            configuration.inputParameters.sampleFormat = paInt16;
            configuration.inputParameters.suggestedLatency = inputInfo->defaultLowInputLatency;
            configuration.inputParameters.hostApiSpecificStreamInfo =
                &configuration.inputWasapiInfo;

            configuration.outputParameters = {};
            configuration.outputParameters.device = outputDevice;
            configuration.outputParameters.channelCount = outputChannels;
            configuration.outputParameters.sampleFormat = paInt16;
            configuration.outputParameters.suggestedLatency = outputInfo->defaultLowOutputLatency;
            configuration.outputParameters.hostApiSpecificStreamInfo =
                &configuration.outputWasapiInfo;

            const PaError support = Pa_IsFormatSupported(
                &configuration.inputParameters,
                &configuration.outputParameters,
                kSampleRate);
            attempts << "  input=" << inputChannels
                     << "ch, output=" << outputChannels
                     << "ch: " << Pa_GetErrorText(support) << '\n';

            if (support == paFormatIsSupported) {
                diagnostic = attempts.str();
                return true;
            }
        }
    }

    diagnostic =
        "No WASAPI exclusive 48kHz/16-bit PCM full-duplex format was supported.\n" +
        attempts.str();
    return false;
}

} // namespace voice::audio
