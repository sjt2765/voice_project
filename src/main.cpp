#include "audio/audio_format.h"

#include <cstdint>
#include <iostream>
#include <portaudio.h>

// 오디오 포맷 및 저지연 목표 설정
#define FRAMES_PER_BUFFER   (0)

struct AudioCallbackContext {
    int inputChannels = 0;
    int outputChannels = 0;
};

// 오디오 처리를 위한 논블로킹 콜백 함수
// 사운드 카드가 160 프레임을 처리할 때마다 이 함수가 자동으로 호출됩니다.
// static int audioCallback(const void *inputBuffer, void *outputBuffer,
//                          unsigned long framesPerBuffer,
//                          const PaStreamCallbackTimeInfo* timeInfo,
//                          PaStreamCallbackFlags statusFlags,
//                          void *userData)
// {
//     // ML 모델 입출력을 위해 32비트 Float 형태로 캐스팅
//     float *in = (float*)inputBuffer;
//     float *out = (float*)outputBuffer;

//     if (in == nullptr) {
//         // 입력 버퍼가 비어있다면 무음(0) 처리
//         for (unsigned int i = 0; i < framesPerBuffer; i++) {
//             out[i] = 0.0f;
//         }
//     } else {
//         // [이후 AI 모델 추론 코드가 들어갈 자리]
//         // 현재는 마이크 입력을 아무 처리 없이 스피커 버퍼로 그대로 복사 (Loopback)
//         for (unsigned int i = 0; i < framesPerBuffer; i++) {
//             out[i] = in[i];
//         }
//     }

//     return paContinue; // 스트림을 계속 유지
// }

// 오디오 처리를 위한 논블로킹 콜백 함수
static int audioCallback(const void *inputBuffer, void *outputBuffer,
                         unsigned long framesPerBuffer,
                         const PaStreamCallbackTimeInfo* timeInfo,
                         PaStreamCallbackFlags statusFlags,
                         void *userData)
{
    const auto* in = static_cast<const std::int16_t*>(inputBuffer);
    auto* out = static_cast<std::int16_t*>(outputBuffer);
    const auto* context = static_cast<const AudioCallbackContext*>(userData);

    // 타임스탬프를 이용한 레이턴시 계산 (밀리초 단위)
    // DAC(스피커 출력 예정 시간) - ADC(마이크 입력된 시간)
    double latencyMs = (timeInfo->outputBufferDacTime - timeInfo->inputBufferAdcTime) * 1000.0;

    // 콜백 호출 횟수를 세기 위한 정적 변수
    static int callCount = 0;
    callCount++;

    // 주의: 콜백 함수 내부에서 std::cout을 과도하게 호출하면(I/O 블로킹)
    // 스레드가 지연되어 오디오에 끊김(Underrun)이 발생함.
    // 따라서 1초(약 100번 콜백)에 한 번씩만 레이턴시를 출력하도록 제한.
    if (callCount % 10 == 0) { // 100 -> 10으로 감소?
        std::cout << "[System Metric] Current round-trip latency: " << latencyMs << " ms" << std::endl;
    }

    for (unsigned int i = 0; i < framesPerBuffer; i++) {
        const float monoInput = voice::audio::readMonoPcm16(
            in, i, context->inputChannels);
        voice::audio::writeMonoPcm16(
            out, i, context->outputChannels, monoInput);
    }

    return paContinue;
}

int main() {
    PaError err;
    AudioCallbackContext callbackContext{};

    std::cout << "Starting PortAudio 10ms low-latency loopback test..." << std::endl;

    err = Pa_Initialize();
    if (err != paNoError) goto error;

    PaStream *stream;
    
    // 입력(마이크) 파라미터 설정
    PaStreamParameters inputParameters;
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        std::cerr << "Error: Cannot find the default microphone device." << std::endl;
        goto error;
    }
    const PaDeviceInfo* inputInfo = Pa_GetDeviceInfo(inputParameters.device);
    inputParameters.channelCount = voice::audio::preferredDeviceChannels(inputInfo->maxInputChannels);
    inputParameters.sampleFormat = paInt16;
    inputParameters.suggestedLatency = inputInfo->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    // 출력(스피커/이어폰) 파라미터 설정
    PaStreamParameters outputParameters;
    outputParameters.device = Pa_GetDefaultOutputDevice();
    if (outputParameters.device == paNoDevice) {
        std::cerr << "Error: Cannot find the default speaker device." << std::endl;
        goto error;
    }
    const PaDeviceInfo* outputInfo = Pa_GetDeviceInfo(outputParameters.device);
    outputParameters.channelCount = voice::audio::preferredDeviceChannels(outputInfo->maxOutputChannels);
    outputParameters.sampleFormat = paInt16;
    outputParameters.suggestedLatency = outputInfo->defaultLowOutputLatency;
    outputParameters.hostApiSpecificStreamInfo = nullptr;

    callbackContext = AudioCallbackContext{
        inputParameters.channelCount,
        outputParameters.channelCount
    };

    std::cout << "[System] Device format: " << voice::audio::kSampleRate
              << " Hz, 16-bit PCM, input=" << callbackContext.inputChannels
              << "ch, output=" << callbackContext.outputChannels << "ch" << std::endl;

    // 오디오 스트림 열기
    err = Pa_OpenStream(&stream,
                        &inputParameters,
                        &outputParameters,
                        voice::audio::kSampleRate,
                        FRAMES_PER_BUFFER,
                        paClipOff, // 클리핑 방지 오버헤드 제거
                        audioCallback,
                        &callbackContext);
    if (err != paNoError) goto error;

    // 오디오 스트림 시작
    err = Pa_StartStream(stream);
    if (err != paNoError) goto error;

    std::cout << "\nSpeak into the microphone. You will hear it instantly through your earphones for 10 seconds." << std::endl;
    std::cout << "(Please make sure to wear earphones to prevent acoustic feedback)" << std::endl;
    
    // 10초간 스레드 대기 (오디오는 백그라운드 콜백 스레드에서 계속 동작)
    Pa_Sleep(10000);

    // 스트림 정리 및 종료
    err = Pa_StopStream(stream);
    if (err != paNoError) goto error;

    err = Pa_CloseStream(stream);
    if (err != paNoError) goto error;

    Pa_Terminate();
    std::cout << "Test completed successfully." << std::endl;
    return 0;

error:
    Pa_Terminate();
    std::cerr << "PortAudio Error: " << Pa_GetErrorText(err) << std::endl;
    return -1;
}
