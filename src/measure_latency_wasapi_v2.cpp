#include "audio/audio_format.h"
#include "audio/wasapi_exclusive_config.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <portaudio.h>

// [최적화] 48kHz에서 128프레임은 약 2.67ms이다. 장치/드라이버가 이 크기를 지원해야 한다.
constexpr unsigned long kFramesPerBuffer = 128;

struct LatencyCallbackContext {
    int inputChannels = 0;
    int outputChannels = 0;
};

static unsigned long long totalFrames = 0;
static unsigned long long impulseFiredFrame = 0;
static bool isImpulseFired = false;
static bool isImpulseDetected = false;

// 임펄스 응답 측정용 콜백 함수 (기존 measure_latency_wasapi.cpp와 동일)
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
            if (monoInput > 0.5f) {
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
    voice::audio::WasapiExclusiveConfiguration deviceConfiguration{};
    std::string formatDiagnostic;
    LatencyCallbackContext callbackContext{};
    std::cout << "Starting Acoustic Impulse Latency Measurement "
                 "(WASAPI Exclusive / Event-driven)..." << std::endl;

    err = Pa_Initialize();
    if (err != paNoError) goto error;

    // WASAPI Host API를 명시적으로 선택한다.
    PaHostApiIndex wasapiIndex = Pa_HostApiTypeIdToHostApiIndex(paWASAPI);
    if (wasapiIndex < 0) {
        std::cerr << "Error: WASAPI is not supported on this system." << std::endl;
        Pa_Terminate();
        return -1;
    }

    const PaHostApiInfo* apiInfo = Pa_GetHostApiInfo(wasapiIndex);
    std::cout << "[System] Selected Host API: " << apiInfo->name << std::endl;

    PaStream *stream = nullptr;
    if (apiInfo->defaultInputDevice == paNoDevice) {
        std::cerr << "Error: No default input device found for WASAPI." << std::endl;
        goto error;
    }
    if (apiInfo->defaultOutputDevice == paNoDevice) {
        std::cerr << "Error: No default output device found for WASAPI." << std::endl;
        goto error;
    }

    // [변경] 프로젝트 공통 장치 형식인 48kHz/16-bit PCM을 사용한다.
    // 2채널을 우선하되 모노 마이크는 1채널 조합으로 자동 대체한다.
    if (!voice::audio::configureExclusivePcm16(
            apiInfo->defaultInputDevice,
            apiInfo->defaultOutputDevice,
            deviceConfiguration,
            formatDiagnostic)) {
        std::cerr << "Error: " << formatDiagnostic << std::endl;
        goto error;
    }

    callbackContext = LatencyCallbackContext{
        deviceConfiguration.inputParameters.channelCount,
        deviceConfiguration.outputParameters.channelCount
    };

    std::cout << "[System] Device format: " << voice::audio::kSampleRate
              << " Hz, 16-bit PCM, input=" << callbackContext.inputChannels
              << "ch, output=" << callbackContext.outputChannels << "ch" << std::endl;

    err = Pa_OpenStream(&stream,
                        &deviceConfiguration.inputParameters,
                        &deviceConfiguration.outputParameters,
                        voice::audio::kSampleRate,
                        kFramesPerBuffer,
                        paClipOff,
                        measureCallback,
                        &callbackContext);
    if (err != paNoError) goto error;

    // [추가] PortAudio가 실제로 설정한 입출력 지연을 출력해 음향 왕복 측정값과 비교한다.
    if (const PaStreamInfo* streamInfo = Pa_GetStreamInfo(stream)) {
        std::cout << "[System] Reported input latency: "
                  << streamInfo->inputLatency * 1000.0 << " ms" << std::endl;
        std::cout << "[System] Reported output latency: "
                  << streamInfo->outputLatency * 1000.0 << " ms" << std::endl;
    }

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
