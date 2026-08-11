#include <iostream>
#include <portaudio.h>

#define SAMPLE_RATE         (16000)
#define FRAMES_PER_BUFFER   (160)
#define NUM_CHANNELS        (1)

// 누적 프레임 및 상태를 추적하기 위한 전역 변수
static unsigned long long totalFrames = 0;
static unsigned long long impulseFiredFrame = 0;
static bool isImpulseFired = false;
static bool isImpulseDetected = false;

// 임펄스 응답 측정용 콜백 함수
static int measureCallback(const void *inputBuffer, void *outputBuffer,
                           unsigned long framesPerBuffer,
                           const PaStreamCallbackTimeInfo* timeInfo,
                           PaStreamCallbackFlags statusFlags,
                           void *userData)
{
    float *in = (float*)inputBuffer;
    float *out = (float*)outputBuffer;

    // 1. 입력 버퍼 분석: 마이크로 들어온 임펄스 탐지
    if (isImpulseFired && !isImpulseDetected && in != nullptr) {
        for (unsigned int i = 0; i < framesPerBuffer; i++) {
            // 볼륨 임계값(0.5)을 넘는 강한 신호 포착 시
            if (in[i] > 0.5f) { 
                unsigned long long detectedFrame = totalFrames + i;
                
                // 프레임 차이를 이용해 지연시간(ms) 계산
                double latencyMs = (detectedFrame - impulseFiredFrame) * 1000.0 / SAMPLE_RATE;
                
                std::cout << "\n[Measurement] Impulse detected!" << std::endl;
                std::cout << "[Measurement] True Round-Trip Latency: " << latencyMs << " ms" << std::endl;
                
                isImpulseDetected = true;
                break;
            }
        }
    }

    // 2. 출력 버퍼 제어: 스피커로 임펄스 펄스 발사
    for (unsigned int i = 0; i < framesPerBuffer; i++) {
        // 정확히 16000 프레임(1초)이 되는 순간 최대 볼륨 펄스 생성
        if (totalFrames == 16000 && !isImpulseFired) {
            out[i] = 1.0f; 
            impulseFiredFrame = totalFrames + i;
            isImpulseFired = true;
            if (i == 0) std::cout << "[Measurement] 1 second passed: Firing impulse!" << std::endl;
        } else {
            out[i] = 0.0f;
        }
    }

    totalFrames += framesPerBuffer;
    return (isImpulseDetected) ? paComplete : paContinue; // 탐지 완료 시 스트림 종료
}

int main() {
    PaError err;
    std::cout << "Starting Acoustic Impulse Latency Measurement..." << std::endl;
    std::cout << "Make sure your speakers are loud and NO earphones are plugged in." << std::endl;

    err = Pa_Initialize();
    if (err != paNoError) goto error;

    PaStream *stream;
    
    PaStreamParameters inputParameters;
    inputParameters.device = Pa_GetDefaultInputDevice();
    inputParameters.channelCount = NUM_CHANNELS;
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(inputParameters.device)->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    PaStreamParameters outputParameters;
    outputParameters.device = Pa_GetDefaultOutputDevice();
    outputParameters.channelCount = NUM_CHANNELS;
    outputParameters.sampleFormat = paFloat32;
    outputParameters.suggestedLatency = Pa_GetDeviceInfo(outputParameters.device)->defaultLowOutputLatency;
    outputParameters.hostApiSpecificStreamInfo = nullptr;

    err = Pa_OpenStream(&stream, &inputParameters, &outputParameters,
                        SAMPLE_RATE, FRAMES_PER_BUFFER, paClipOff, measureCallback, nullptr);
    if (err != paNoError) goto error;

    err = Pa_StartStream(stream);
    if (err != paNoError) goto error;

    std::cout << "Listening for impulse... (Will timeout in 5 seconds if not detected)" << std::endl;
    
    // 최대 5초 대기 (콜백에서 paComplete 반환 시 일찍 종료됨)
    while(Pa_IsStreamActive(stream) == 1 && totalFrames < SAMPLE_RATE * 5) {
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