#include "audio/audio_format.h"

#include <cstdint>
#include <iostream>
#include <portaudio.h>

constexpr unsigned long kFramesPerBuffer = 480;

struct LatencyCallbackContext {
    int inputChannels = 0;
    int outputChannels = 0;
};

static unsigned long long totalFrames = 0;
static unsigned long long impulseFiredFrame = 0;
static bool isImpulseFired = false;
static bool isImpulseDetected = false;

// 임펄스 응답 측정용 콜백 함수 (이전과 동일)
static int measureCallback(const void *inputBuffer, void *outputBuffer,
                           unsigned long framesPerBuffer,
                           const PaStreamCallbackTimeInfo* timeInfo,
                           PaStreamCallbackFlags statusFlags,
                           void *userData)
{
    const auto* in = static_cast<const std::int16_t*>(inputBuffer);
    auto* out = static_cast<std::int16_t*>(outputBuffer);
    const auto* context = static_cast<const LatencyCallbackContext*>(userData);

    if (isImpulseFired && !isImpulseDetected && in != nullptr) {
        for (unsigned int i = 0; i < framesPerBuffer; i++) {
            const float monoInput = voice::audio::readMonoPcm16(
                in, i, context->inputChannels);
            if (monoInput > 0.5f) {  // 입력 임계값 0.5f를 넘는 강한 신호 포착 시
                unsigned long long detectedFrame = totalFrames + i;
                
                double latencyMs = (detectedFrame - impulseFiredFrame) * 1000.0 /
                                   voice::audio::kSampleRate;
                
                std::cout << "\n[Measurement] Impulse detected!" << std::endl;
                std::cout << "[Measurement] True Round-Trip Latency: " << latencyMs << " ms" << std::endl;
                
                isImpulseDetected = true;
                break;
            }
        }
    }

    for (unsigned int i = 0; i < framesPerBuffer; i++) {
        const bool fireImpulse =
            totalFrames + i == static_cast<unsigned long long>(voice::audio::kSampleRate) &&
            !isImpulseFired;
        voice::audio::writeMonoPcm16(
            out, i, context->outputChannels, fireImpulse ? 1.0f : 0.0f);
        if (fireImpulse) {
            impulseFiredFrame = totalFrames + i;
            isImpulseFired = true;
            if (i == 0) std::cout << "[Measurement] 1 second passed: Firing impulse!" << std::endl;
        }
    }

    totalFrames += framesPerBuffer;
    return (isImpulseDetected) ? paComplete : paContinue;
}

int main() {
    PaError err;
    LatencyCallbackContext callbackContext{};
    std::cout << "Starting Acoustic Impulse Latency Measurement (v2: WASAPI Only)..." << std::endl;

    err = Pa_Initialize();
    if (err != paNoError) goto error;

    // =====================================================================
    // [최적화 1] Host API를 WASAPI로 강제 지정
    // =====================================================================
    PaHostApiIndex wasapiIndex = Pa_HostApiTypeIdToHostApiIndex(paWASAPI);
    if (wasapiIndex < 0) {
        std::cerr << "Error: WASAPI is not supported on this system." << std::endl;
        Pa_Terminate();
        return -1;
    }

    const PaHostApiInfo* apiInfo = Pa_GetHostApiInfo(wasapiIndex);
    std::cout << "[System] Selected Host API: " << apiInfo->name << std::endl;

    PaStream *stream;
    PaStreamParameters inputParameters;
    
    // WASAPI 호스트 전용 기본 입력 장치 가져오기
    inputParameters.device = apiInfo->defaultInputDevice;
    if (inputParameters.device == paNoDevice) {
        std::cerr << "Error: No default input device found for WASAPI." << std::endl;
        goto error;
    }
    const PaDeviceInfo* inputInfo = Pa_GetDeviceInfo(inputParameters.device);
    inputParameters.channelCount = voice::audio::preferredDeviceChannels(inputInfo->maxInputChannels);
    inputParameters.sampleFormat = paInt16;
    inputParameters.suggestedLatency = inputInfo->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    PaStreamParameters outputParameters;
    
    // WASAPI 호스트 전용 기본 출력 장치 가져오기
    outputParameters.device = apiInfo->defaultOutputDevice;
    if (outputParameters.device == paNoDevice) {
        std::cerr << "Error: No default output device found for WASAPI." << std::endl;
        goto error;
    }
    const PaDeviceInfo* outputInfo = Pa_GetDeviceInfo(outputParameters.device);
    outputParameters.channelCount = voice::audio::preferredDeviceChannels(outputInfo->maxOutputChannels);
    outputParameters.sampleFormat = paInt16;
    outputParameters.suggestedLatency = outputInfo->defaultLowOutputLatency;
    outputParameters.hostApiSpecificStreamInfo = nullptr;

    callbackContext = LatencyCallbackContext{
        inputParameters.channelCount,
        outputParameters.channelCount
    };

    err = Pa_OpenStream(&stream, &inputParameters, &outputParameters,
                        voice::audio::kSampleRate, kFramesPerBuffer, paClipOff,
                        measureCallback, &callbackContext);
    if (err != paNoError) goto error;

    err = Pa_StartStream(stream);
    if (err != paNoError) goto error;

    std::cout << "Listening for impulse... (Will timeout in 5 seconds if not detected)" << std::endl;
    
    while(Pa_IsStreamActive(stream) == 1 &&
          totalFrames < static_cast<unsigned long long>(voice::audio::kSampleRate) * 5) {
        Pa_Sleep(100);
    }

    err = Pa_CloseStream(stream);
    if (err != paNoError) goto error;

    Pa_Terminate();
    if (!isImpulseDetected) {
        std::cout << "Measurement failed: Could not detect the impulse." << std::endl;
    }
    return 0;

error:
    Pa_Terminate();
    std::cerr << "PortAudio Error: " << Pa_GetErrorText(err) << std::endl;
    return -1;
}
