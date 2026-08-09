#include <iostream>
#include <portaudio.h>

// 오디오 포맷 및 저지연 목표 설정
#define SAMPLE_RATE         (16000) // 음성 처리용 표준 16kHz
#define FRAMES_PER_BUFFER   (160)   // 16kHz 기준 160 프레임 = 10ms 지연
#define NUM_CHANNELS        (1)     // 모노(Mono) 채널

// 오디오 처리를 위한 논블로킹 콜백 함수
// 사운드 카드가 160 프레임을 처리할 때마다 이 함수가 자동으로 호출됩니다.
static int audioCallback(const void *inputBuffer, void *outputBuffer,
                         unsigned long framesPerBuffer,
                         const PaStreamCallbackTimeInfo* timeInfo,
                         PaStreamCallbackFlags statusFlags,
                         void *userData)
{
    // ML 모델 입출력을 위해 32비트 Float 형태로 캐스팅
    float *in = (float*)inputBuffer;
    float *out = (float*)outputBuffer;

    if (in == nullptr) {
        // 입력 버퍼가 비어있다면 무음(0) 처리
        for (unsigned int i = 0; i < framesPerBuffer; i++) {
            out[i] = 0.0f;
        }
    } else {
        // [이후 AI 모델 추론 코드가 들어갈 자리]
        // 현재는 마이크 입력을 아무 처리 없이 스피커 버퍼로 그대로 복사 (Loopback)
        for (unsigned int i = 0; i < framesPerBuffer; i++) {
            out[i] = in[i];
        }
    }

    return paContinue; // 스트림을 계속 유지
}

int main() {
    PaError err;

    std::cout << "PortAudio 10ms 저지연 루프백 테스트 시작..." << std::endl;

    err = Pa_Initialize();
    if (err != paNoError) goto error;

    PaStream *stream;
    
    // 입력(마이크) 파라미터 설정
    PaStreamParameters inputParameters;
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        std::cerr << "에러: 기본 마이크 장치를 찾을 수 없습니다." << std::endl;
        goto error;
    }
    inputParameters.channelCount = NUM_CHANNELS;
    inputParameters.sampleFormat = paFloat32; // 32비트 Float 설정
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(inputParameters.device)->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    // 출력(스피커/이어폰) 파라미터 설정
    PaStreamParameters outputParameters;
    outputParameters.device = Pa_GetDefaultOutputDevice();
    if (outputParameters.device == paNoDevice) {
        std::cerr << "에러: 기본 스피커 장치를 찾을 수 없습니다." << std::endl;
        goto error;
    }
    outputParameters.channelCount = NUM_CHANNELS;
    outputParameters.sampleFormat = paFloat32;
    outputParameters.suggestedLatency = Pa_GetDeviceInfo(outputParameters.device)->defaultLowOutputLatency;
    outputParameters.hostApiSpecificStreamInfo = nullptr;

    // 오디오 스트림 열기
    err = Pa_OpenStream(&stream,
                        &inputParameters,
                        &outputParameters,
                        SAMPLE_RATE,
                        FRAMES_PER_BUFFER,
                        paClipOff, // 클리핑 방지 오버헤드 제거
                        audioCallback,
                        nullptr); // userdata는 현재 사용 안 함
    if (err != paNoError) goto error;

    // 오디오 스트림 시작
    err = Pa_StartStream(stream);
    if (err != paNoError) goto error;

    std::cout << "\n마이크에 대고 말해보세요. 10초 동안 이어폰으로 즉시 들립니다." << std::endl;
    std::cout << "(하울링 방지를 위해 반드시 이어폰을 착용해 주세요)" << std::endl;
    
    // 10초간 스레드 대기 (오디오는 백그라운드 콜백 스레드에서 계속 동작)
    Pa_Sleep(10000);

    // 스트림 정리 및 종료
    err = Pa_StopStream(stream);
    if (err != paNoError) goto error;

    err = Pa_CloseStream(stream);
    if (err != paNoError) goto error;

    Pa_Terminate();
    std::cout << "테스트가 성공적으로 종료되었습니다." << std::endl;
    return 0;

error:
    Pa_Terminate();
    std::cerr << "PortAudio 에러 발생: " << Pa_GetErrorText(err) << std::endl;
    return -1;
}