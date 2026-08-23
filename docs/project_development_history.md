# 저지연 실시간 음성 강화 프로젝트 개발 기록

- 최초 문서 기준일: 2026-08-13
- 최종 업데이트: 2026-08-23 18:24:15 KST (UTC+09:00)
- 프로젝트 경로: `C:\voice_project`
- 현재 단계: RNNoise 실제 장치 기준선 완료, GTCRN C++ 동기식 전체 스트리밍 경로 완료, callback/worker 분리용 SPSC block queue 검증 완료
- 다음 주요 단계: SPSC queue를 사용한 비동기 GTCRN worker 파이프라인, 실제 시간 pacing, GTCRN WASAPI 실시간 통합

## 1. 프로젝트 개요

이 프로젝트의 목적은 Windows 환경에서 실시간 오디오 입출력 파이프라인을 구축하고, 전체 지연 시간을 측정·최적화한 뒤, 경량 음성/음향 AI 모델을 파이프라인에 통합하는 것이다.

최종적으로는 다음 흐름을 실시간으로 처리하는 시스템을 목표로 한다.

```text
마이크 입력
  -> 운영체제 및 오디오 드라이버 입력 버퍼
  -> 전처리 및 프레임 구성
  -> 음성 강화 AI 추론
  -> 후처리
  -> 운영체제 및 오디오 드라이버 출력 버퍼
  -> 스피커 또는 헤드폰 출력
```

핵심 연구 목표는 CPU와 GPU만 사용하여 청각 보조 애플리케이션과 자연스러운 실시간 대화에 사용할 수 있는 매우 낮은 지연 시간을 달성하는 것이다. 목표값은 엔드투엔드 10 ms 이하이지만, 이는 일반적인 PC 오디오 환경에서 상당히 공격적인 목표다. 따라서 오디오 입출력 지연, 모델의 알고리즘 지연, 추론 시간, 프레임 대기 시간 등을 분리해 측정하고 최적화해야 한다.

## 2. 지연 시간의 정의

프로젝트에서 다루는 지연 시간은 한 종류가 아니다. 측정 결과를 해석할 때 다음 항목을 구분해야 한다.

| 구분 | 설명 |
|---|---|
| 입력 장치 지연 | 마이크에서 수집된 신호가 애플리케이션 입력 버퍼까지 도달하는 시간 |
| 입력 버퍼 지연 | 드라이버와 오디오 API가 입력 샘플을 모으는 시간 |
| 프레임 구성 지연 | AI 모델이 요구하는 프레임 크기만큼 샘플이 쌓일 때까지 기다리는 시간 |
| 알고리즘 지연 | STFT 창, look-ahead, overlap-add, 모델 구조 등으로 인해 필연적으로 발생하는 지연 |
| 추론 시간 | CPU 또는 GPU에서 모델 연산을 수행하는 데 걸리는 시간 |
| 메모리 전송 지연 | CPU 버퍼와 GPU VRAM 사이의 입력·출력 전송 시간 |
| 출력 버퍼 지연 | 처리된 샘플이 출력 장치로 전달되기 전 대기하는 시간 |
| 출력 장치 지연 | 드라이버에서 실제 스피커·헤드폰 출력까지 걸리는 시간 |
| 엔드투엔드 지연 | 실제 음향 입력부터 실제 음향 출력까지의 전체 시간 |

PortAudio가 보고하는 `inputLatency`와 `outputLatency`, 콜백 실행 시간, 모델 추론 시간만으로는 실제 엔드투엔드 지연을 확정할 수 없다. 최종 지연은 물리적 루프백 또는 별도의 입출력 연결을 이용해 측정해야 한다.

## 3. 개발 환경과 기술 스택

현재 프로젝트는 다음 환경과 구성요소를 사용한다.

| 항목 | 내용 |
|---|---|
| 운영체제 | Windows |
| 언어 | C++17, RNNoise 내부 C99 |
| 빌드 시스템 | CMake |
| 패키지 관리 | vcpkg |
| 오디오 API | PortAudio, Windows WASAPI |
| 음성 강화 모델 | RNNoise v0.2 |
| 향후 연구 모델 | GTCRN |
| 주요 샘플레이트 | 48,000 Hz |
| 장치 채널 | 입력·출력 2채널 우선, 모노 endpoint는 1채널 대체 |
| 장치 스트림 형식 | 48kHz, signed 16-bit PCM |
| RNNoise 내부 형식 | 48kHz, 모노 float `-1~1` |
| RNNoise 고정 프레임 | 480 samples, 48 kHz 기준 10 ms |

RNNoise는 `third_party/rnnoise`에 소스 형태로 포함되어 있다. 사용 중인 버전 정보는 다음과 같다.

- RNNoise release: `v0.2`
- Upstream commit: `904a876dce1f9ab8860c0a5000ed151f9f6eef58`
- Model version: `0b50c45`
- Upstream: `https://github.com/xiph/rnnoise`

Windows에서 vcpkg RNNoise 포트를 직접 사용할 수 없는 문제 때문에 upstream 소스를 vendoring했다. 또한 upstream generic vector 구현이 Opus 내부 헤더를 참조하는 문제를 보완하기 위해 로컬 호환 헤더 `src/os_support.h`를 추가하여 `OPUS_CLEAR` 등의 필요한 정의를 제공한다.

## 4. 개발 진행 과정

### 4.1 PortAudio 기본 입출력 확인

첫 단계에서는 `src/main.cpp`로 가장 단순한 실시간 패스스루를 구성했다.

- 샘플레이트: 16 kHz
- 모노 입력 및 모노 출력
- 입력 데이터를 그대로 출력 버퍼에 복사
- PortAudio가 선택한 기본 입력·출력 장치 사용
- 약 10초 동안 실행
- 콜백의 `timeInfo`를 사용하여 출력 DAC 시각과 입력 ADC 시각의 차이를 표시

이 단계의 목적은 지연 최적화가 아니라 PortAudio 스트림과 콜백 방식의 기본 동작을 확인하는 것이었다.

### 4.2 임펄스 기반 지연 측정 도입

`src/measure_latency_v1.cpp`에서는 지연 측정 방식을 추가했다.

- 샘플레이트를 RNNoise와 동일한 48 kHz로 변경
- 콜백 크기를 480 samples로 설정
- 시작 후 약 1초 시점에 출력으로 임펄스를 발생
- 마이크 입력에서 임계값 `0.5`를 넘는 신호를 검출
- 임펄스 출력 프레임과 검출 프레임의 차이를 시간으로 변환
- 최대 약 5초 동안 검출을 기다림

이 방식은 스피커에서 출력한 임펄스를 마이크로 다시 받는 음향 루프백 지연을 측정할 수 있다. 다만 방의 반사, 스피커와 마이크 거리, 장치의 자동 음량 조절 및 잡음 억제 기능에도 영향을 받는다.

파일 이름이나 출력 문구에 WMME가 포함될 수 있지만, 해당 구현은 PortAudio 기본 장치를 사용하며 host API를 코드에서 강제로 WMME로 지정하지는 않는다.

### 4.3 WASAPI 장치 선택

`src/measure_latency_wasapi.cpp`에서는 PortAudio의 WASAPI host API를 명시적으로 탐색하고, WASAPI의 기본 입력 및 출력 장치를 사용하도록 변경했다.

기존 임펄스 측정 구조는 유지했으며 다음 조건을 사용했다.

- 48 kHz
- 모노 `paFloat32`
- 480 samples 콜백
- WASAPI host API의 기본 입력·출력 장치

이 버전은 WASAPI를 사용하지만 host-specific stream 설정을 전달하지 않으므로 독점 모드와 Pro Audio 스레드 우선순위 같은 최적화는 적용하지 않은 기준선이다.

### 4.4 WASAPI 독점·이벤트 모드 최적화

`src/measure_latency_wasapi_v2.cpp`에서는 기존 측정 코드의 전체 구조를 유지하면서 저지연 설정을 추가했다.

적용된 주요 최적화는 다음과 같다.

- WASAPI 독점 모드: `paWinWasapiExclusive`
- 이벤트 기반 처리: `paWinWasapiPolling`을 설정하지 않음
- Pro Audio 스레드 우선순위: `paWinWasapiThreadPriority`
- 우선순위 값: `eThreadPriorityProAudio`
- 명시적 샘플 형식 지정: `paWinWasapiExplicitSampleFormat`
- 콜백 크기: 128 samples
- 48 kHz에서 콜백 주기: 약 2.67 ms
- `PaStreamInfo`가 보고하는 입력 및 출력 지연 표시

128 samples는 오디오 API가 자주 콜백을 호출하도록 하여 버퍼 대기 시간을 줄인다. 반면 콜백 하나의 처리 가능 시간이 약 2.67 ms로 짧아지기 때문에, 추론 시간 변동이나 운영체제 스케줄링 지연에 더 민감해진다.

독점 모드는 다른 애플리케이션과 장치를 공유하지 않으므로 Windows 오디오 믹서와 공유 모드 버퍼를 우회할 가능성이 있지만, 선택한 장치가 48 kHz, 모노, float32 및 요청 버퍼 조건을 지원해야 한다.

### 4.5 음성 강화 모델 선정

모델 통합 순서는 RNNoise를 먼저 적용하고, 이후 GTCRN을 최적화하여 교체하는 방향으로 결정했다.

RNNoise를 첫 모델로 선택한 이유는 다음과 같다.

- 공식 C API를 제공하므로 C++ 실시간 파이프라인에 직접 연결하기 쉽다.
- 48 kHz 모노 스트리밍 처리를 기본으로 사용한다.
- 모델 상태를 `DenoiseState`로 유지하는 구조가 명확하다.
- CPU에서 가볍게 동작하여 오디오 시스템 자체의 병목을 먼저 확인하기 좋다.
- GPU 전송이나 추론 런타임 문제 없이 버퍼링, 프레임 조립, 콜백 안정성을 검증할 수 있다.
- AI를 사용하지 않는 패스스루와 동일한 조건으로 비교하기 쉽다.

RNNoise는 최종 10 ms 이하 모델이라기보다 시스템 통합 기준선이다. 고정 프레임이 480 samples, 즉 10 ms이고 내부 분석·합성 과정에서도 추가 알고리즘 지연이 발생할 수 있기 때문이다.

GTCRN은 이후 연구 대상으로 선택했다. 매우 적은 파라미터와 연산량으로 좋은 음성 강화 품질을 목표로 설계되어 모델 구조 최적화 연구에 적합하다. 다만 원본 구조의 16 kHz STFT 설정인 `n_fft=512`, `hop=256`은 각각 약 32 ms 창과 16 ms hop을 사용하므로 원본 그대로는 10 ms 이하 목표에 맞지 않는다. 짧은 창과 hop, causal 처리, zero look-ahead, 상태 유지형 스트리밍 구조로 다시 설계하고 재학습해야 한다.

### 4.6 RNNoise 소스 통합

RNNoise v0.2 소스를 `third_party/rnnoise`에 포함하고 CMake 정적 라이브러리 `rnnoise`로 빌드하도록 구성했다.

빌드에 포함한 주요 C 소스는 다음과 같다.

```text
denoise.c
rnn.c
pitch.c
kiss_fft.c
celt_lpc.c
nnet.c
nnet_default.c
parse_lpcnet_weights.c
rnnoise_data.c
rnnoise_tables.c
```

RNNoise의 C 코드는 C99로, 애플리케이션 코드는 C++17로 빌드한다. MSVC에서는 프로젝트 소스의 UTF-8 처리를 위해 `/utf-8` 옵션을 사용하고 RNNoise upstream 코드에서 발생하는 일부 경고를 억제했다.

### 4.7 RNNoise C++ 래퍼 구현

`src/audio/rnnoise_enhancer.h`와 `src/audio/rnnoise_enhancer.cpp`에 `RnnoiseEnhancer`를 구현했다.

주요 역할은 다음과 같다.

- 시작 시 `rnnoise_get_frame_size()`가 480인지 확인
- 오디오 스트림 시작 전에 `DenoiseState` 생성
- 종료 시 상태 제거
- 정규화된 모노 float `-1~1` 샘플을 RNNoise 입력 범위로 변환
- RNNoise 출력값을 다시 float 오디오 범위로 복원
- NaN과 무한대 검사 및 샘플 클램핑
- 프레임별 VAD 확률 반환

RNNoise 모델은 PCM16 크기 범위로 학습되어 있으므로 처리 직전에 float 샘플을 `32768.0f`배하고, 처리 후 다시 `32768.0f`로 나눈다.

```text
PortAudio float [-1, 1]
  -> clamp 및 finite 검사
  -> × 32768
  -> rnnoise_process_frame()
  -> ÷ 32768
  -> clamp 및 finite 검사
  -> PortAudio float [-1, 1]
```

RNNoise 상태 생성과 해제는 오디오 콜백 밖에서 수행되므로 콜백 실행 중 동적 메모리 할당을 발생시키지 않는다.

### 4.8 고정 크기 FIFO 구현

`src/audio/fixed_audio_fifo.h`에는 동적 메모리 할당이 없는 원형 FIFO `FixedAudioFifo`를 구현했다.

- 내부 저장소로 `std::array` 사용
- 단일 샘플 또는 블록 push 지원
- 단일 샘플 pop 지원
- 무음 삽입 지원
- 현재 크기와 남은 공간 확인 지원
- 실행 중 메모리 할당 없음

오디오 콜백 크기가 128 samples이더라도 RNNoise는 항상 정확히 480 samples를 요구한다. FIFO와 프레임 누적 버퍼는 이 서로 다른 크기를 연결하는 역할을 한다.

### 4.9 프레임 어댑터 구현

`src/audio/framed_rnnoise_processor.h`와 `src/audio/framed_rnnoise_processor.cpp`에 `FramedRnnoiseProcessor`를 구현했다.

지원 모드는 세 가지다.

| 모드 | 처리 방식 | 목적 |
|---|---|---|
| `RawBypass` | 입력 콜백 데이터를 즉시 출력으로 복사 | 오디오 API 자체의 최소 지연 기준선 |
| `FramedBypass` | 480 samples로 프레임만 구성하고 변경 없이 출력 | RNNoise 연산을 제외한 프레임 대기 지연 측정 |
| `Rnnoise` | 480 samples 구성 후 RNNoise 처리 | 실제 음성 강화 파이프라인 측정 |

128 samples 콜백에서 RNNoise 프레임을 구성하는 흐름은 다음과 같다.

```text
128 + 128 + 128 + 96 samples
          -> 480-sample RNNoise 입력 프레임 완성
          -> RNNoise 처리 또는 framed bypass
          -> 출력 FIFO에 480 samples 저장
          -> 각 128-sample 출력 콜백에서 순서대로 소비
```

`FramedBypass`와 `Rnnoise` 모드에서는 출력 FIFO를 480 samples의 무음으로 초기화한다. 그 결과 실행 시작 직후 출력 언더플로를 방지하고, 프레임 어댑터가 정확히 한 RNNoise 프레임의 고정 지연을 갖게 된다.

오디오 콜백에서는 다음 작업을 피하도록 설계했다.

- 동적 메모리 할당 및 해제
- 파일 입출력
- 콘솔 출력
- mutex 잠금
- 크기가 변하는 컨테이너 사용

프레임 처리 시간은 미리 할당된 고정 배열에 최대 12,000개까지 기록하고, 스트림이 종료된 뒤 통계를 계산한다.

### 4.10 실시간 WASAPI RNNoise 실행기 구현

`src/realtime_rnnoise_wasapi.cpp`는 WASAPI 독점·이벤트 모드와 RNNoise 파이프라인을 결합한 실시간 실행기다.

동일 소스를 서로 다른 콜백 크기로 두 번 빌드한다.

- `realtime_rnnoise_wasapi_480`: 480 samples, 콜백 주기 10 ms
- `realtime_rnnoise_wasapi_128`: 128 samples, 콜백 주기 약 2.67 ms

명령행 옵션은 다음과 같다.

```text
--mode raw|framed|rnnoise
--seconds 1..120
--help
```

실행기는 스트림을 열기 전에 `Pa_IsFormatSupported`로 장치 형식 지원 여부를 확인한다. 실행이 끝나면 다음 정보를 출력한다.

- 선택된 입력 및 출력 장치
- 콜백 프레임 크기와 주기
- PortAudio가 보고한 입력 및 출력 지연
- 총 콜백 수와 처리 샘플 수
- 처리된 RNNoise 프레임 수
- PortAudio 상태 플래그 발생 횟수
- FIFO overflow 및 underflow 횟수
- PortAudio stream CPU load
- 처리 시간 평균, P50, P95, P99, 최대값
- 평균 VAD 확률

실시간 마이크·스피커 실행은 음향 피드백 위험 때문에 자동 테스트하지 않았다. 실제 실행 시에는 반드시 헤드폰을 사용해야 한다.

### 4.11 오프라인 및 파이프라인 검증 구현

실제 장치 없이 RNNoise와 프레임 어댑터의 정확성을 먼저 확인할 수 있도록 두 가지 테스트 실행기를 추가했다.

#### `rnnoise_offline_test`

인자 없이 실행하면 2초 길이의 합성 음성 유사 신호와 잡음을 생성하고 RNNoise로 처리한다.

검증 항목:

- RNNoise 프레임 크기 480 확인
- 입력 및 출력이 유한한 값인지 확인
- 출력이 완전히 0이 아닌지 확인
- 입력·출력 RMS 계산
- 평균 VAD 확률 계산
- 프레임별 추론 시간 백분위수 계산

두 개의 파일 경로를 전달하면 48 kHz, 모노, signed 16-bit little-endian RAW 파일을 처리하여 결과를 저장할 수 있다.

#### `rnnoise_pipeline_test`

실제 PortAudio 장치 없이 콜백 입력을 시뮬레이션하여 다음 조합을 검증한다.

- 콜백 크기 480: raw, framed, rnnoise
- 콜백 크기 128: raw, framed, rnnoise

raw 모드는 입력과 출력이 정확히 일치하는지, framed 모드는 정확히 480 samples 지연 후 원본이 나오는지, RNNoise 모드는 출력이 유한한지 확인한다. 모든 조합에서 FIFO overflow와 underflow도 검사한다.

## 5. 현재 소스 구조

```text
voice_project/
├─ CMakeLists.txt
├─ docs/
│  ├─ project_development_history.md   # 이 문서
│  ├─ rnnoise_experiment.md            # RNNoise 실험 기록
│  ├─ gtcrn_experiment.md              # GTCRN Python/ONNX 실험 기록
│  ├─ gtcrn_cpp_integration_test.md     # GTCRN C++ 통합 테스트 기록
│  └─ model_choose_reason.md            # GTCRN 모델 선정 근거
├─ experiments/
│  └─ gtcrn/
│     ├─ configs/                       # Offline/Streaming 공통 설정
│     ├─ gtcrn_baseline_test.py
│     ├─ gtcrn_baseline_streaming_test.py
│     ├─ gtcrn_baseline_onnx_streaming_test.py
│     ├─ gtcrn_onnx_audio_streaming_test.py
│     ├─ gtcrn_onnx_realtime_pacing_test.py
│     └─ results/                       # 선별한 지표 JSON과 테스트 입력
├─ src/
│  ├─ main.cpp                         # PortAudio 기본 패스스루
│  ├─ measure_latency_v1.cpp           # 기본 임펄스 지연 측정
│  ├─ measure_latency_wasapi.cpp       # WASAPI 기준선 지연 측정
│  ├─ measure_latency_wasapi_v2.cpp    # 독점·이벤트 모드 지연 측정
│  ├─ realtime_rnnoise_wasapi.cpp      # 실시간 WASAPI + RNNoise
│  ├─ rnnoise_offline_test.cpp         # RNNoise 오프라인 테스트
│  ├─ rnnoise_pipeline_test.cpp        # 콜백/프레임 어댑터 테스트
│  ├─ gtcrn_onnx_offline_test.cpp      # Python/C++ ONNX 프레임 동등성 테스트
│  └─ audio/
│     ├─ audio_format.h                # 공통 48kHz/PCM16 형식 및 채널 변환
│     ├─ fixed_audio_fifo.h
│     ├─ framed_rnnoise_processor.h
│     ├─ framed_rnnoise_processor.cpp
│     ├─ rnnoise_enhancer.h
│     ├─ rnnoise_enhancer.cpp
│     ├─ gtcrn_onnx_enhancer.h         # GTCRN ONNX C++ 인터페이스
│     ├─ gtcrn_onnx_enhancer.cpp       # ONNX 세션과 상태 캐시 관리
│     ├─ streaming_stft.h              # 다음 구현 대상
│     ├─ streaming_stft.cpp            # 다음 구현 대상
│     └─ wasapi_exclusive_config.h     # 독점 PCM16 채널 조합 검사
└─ third_party/
   ├─ rnnoise/                          # RNNoise v0.2 vendored 소스
   ├─ gtcrn/                            # GTCRN Git submodule
   └─ onnxruntime-win-x64-1.15.1/      # 로컬 C++ 런타임, Git 제외
```

## 6. CMake 빌드 대상

| 대상 | 설명 |
|---|---|
| `voice_project` | 기본 PortAudio 패스스루 |
| `measure_latency_v1` | 기본 임펄스 지연 측정 |
| `measure_latency_wasapi` | WASAPI 기준선 측정 |
| `measure_latency_wasapi_v2` | WASAPI 독점·이벤트 모드 측정 |
| `rnnoise` | vendored RNNoise C 정적 라이브러리 |
| `rnnoise_enhancer` | RNNoise C++ 래퍼 |
| `rnnoise_offline_test` | 합성 신호 또는 RAW 파일 오프라인 테스트 |
| `rnnoise_realtime_support` | FIFO와 프레임 어댑터 공통 코드 |
| `realtime_rnnoise_wasapi_480` | 480-sample 실시간 RNNoise 실행기 |
| `realtime_rnnoise_wasapi_128` | 128-sample 실시간 RNNoise 실행기 |
| `rnnoise_pipeline_test` | 콜백 크기와 처리 모드 조합 검증 |
| `gtcrn_onnx_enhancer` | GTCRN ONNX Runtime C++ 정적 라이브러리 |
| `gtcrn_onnx_offline_test` | Python/C++ ONNX 출력 및 상태 캐시 동등성 검증 |

## 7. 빌드 및 실행 방법

### 7.1 Release 빌드

현재 CMake 설정은 vcpkg 경로로 `C:/vcpkg/scripts/buildsystems/vcpkg.cmake`를 사용한다.

```powershell
cmake -S . -B build
cmake --build build --config Release
```

### 7.2 자동 검증

```powershell
.\build\Release\rnnoise_offline_test.exe
.\build\Release\rnnoise_pipeline_test.exe
.\build\Release\gtcrn_onnx_offline_test.exe --frames 64 --warmup-frames 100 --repetitions 10 --threads 1
```

### 7.3 실시간 비교 실험

스피커 대신 헤드폰을 착용한 상태에서 실행한다.

```powershell
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode raw --seconds 10
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode framed --seconds 10
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode rnnoise --seconds 10

.\build\Release\realtime_rnnoise_wasapi_128.exe --mode raw --seconds 10
.\build\Release\realtime_rnnoise_wasapi_128.exe --mode framed --seconds 10
.\build\Release\realtime_rnnoise_wasapi_128.exe --mode rnnoise --seconds 10
```

더 자세한 실행 절차와 결과 기록 방법은 `docs/rnnoise_experiment.md`를 참고한다.

## 8. 현재까지의 검증 결과

### 8.1 Release 전체 빌드

현재 구성된 모든 CMake 대상의 Release 빌드가 성공했다.

### 8.2 RNNoise 오프라인 테스트

합성 신호 200 프레임을 처리한 결과는 다음과 같다.

```text
RNNoise frame size: 480 samples
Synthetic frames: 200
Input RMS: 0.146676
Output RMS: 0.133802
Average VAD probability: 0.998241
Inference P50: 488.8 us
Inference P95: 722.6 us
Inference P99: 970.3 us
Inference max: 2363.4 us
RNNoise synthetic validation passed.
```

P99 추론 시간은 128-sample 콜백 주기인 약 2.67 ms보다 짧았다. 그러나 최대값 2.3634 ms는 콜백 주기에 상당히 가깝다. 실제 장치 환경에서는 운영체제 스케줄링, PortAudio 처리, 메모리 복사까지 같은 시간 예산 안에 들어가므로 underrun 가능성을 확인해야 한다.

또한 현재 MSVC 빌드는 RNNoise의 generic 구현을 사용하며 빌드 로그에 벡터화 없이 컴파일된다는 메시지가 나온다. 이후 AVX2 적용 또는 안전한 런타임 SIMD dispatch를 검토할 가치가 있다.

### 8.3 프레임 파이프라인 테스트

다음 여섯 가지 조합이 모두 통과했다.

```text
Mode=raw,     callbackFrames=480: PASS
Mode=framed,  callbackFrames=480: PASS
Mode=rnnoise, callbackFrames=480: PASS
Mode=raw,     callbackFrames=128: PASS
Mode=framed,  callbackFrames=128: PASS
Mode=rnnoise, callbackFrames=128: PASS
```

모든 조합에서 FIFO overflow와 underflow는 0이었다.

### 8.4 아직 수행하지 않은 검증

다음 검증은 실제 오디오 장치와 사용자의 청취 환경이 필요하므로 자동으로 실행하지 않았다.

- WASAPI 독점 48kHz/16-bit PCM 형식 검사 완료: Realtek 입력 2ch, 출력 2ch 지원
- 480 및 128 samples 실시간 실행 시 dropout, underrun, overrun 확인
- raw, framed, rnnoise 모드의 실제 청감 비교
- 물리적 루프백을 이용한 엔드투엔드 지연 측정
- RNNoise 적용 전후의 객관적 음질 지표 측정
- 장시간 실행 시 처리 시간과 CPU load 안정성 확인

## 9. 실험 결과 해석 방법

세 가지 모드를 비교하면 병목을 분리할 수 있다.

```text
raw 지연
  ≈ 오디오 장치 + WASAPI/PortAudio + 콜백 버퍼 지연

framed 지연 - raw 지연
  ≈ 480-sample 프레임 조립 및 고정 출력 지연

rnnoise 지연 - framed 지연
  ≈ RNNoise 계산 및 RNNoise 내부 알고리즘 영향
```

다만 이 관계는 근사치다. 물리적 장치 버퍼와 RNNoise 내부 필터 구조가 완전히 독립적이지 않을 수 있고, 임펄스는 잡음 제거 모델에 의해 약화되거나 변형될 수 있다.

모델 성능을 비교할 때는 평균 추론 시간보다 P95, P99, 최대값이 더 중요하다. 실시간 오디오에서는 대부분의 프레임이 빨라도 단 한 번 콜백 마감 시간을 넘기면 audible dropout이 발생할 수 있기 때문이다.

## 10. 현재 설계의 장점

- raw, framed, rnnoise 모드를 동일 실행기에서 비교할 수 있다.
- RNNoise 상태와 메모리를 콜백 시작 전에 준비한다.
- 콜백 내부에서 동적 메모리 할당, 콘솔 출력, 파일 입출력을 하지 않는다.
- 128-sample 콜백과 480-sample 모델 프레임을 고정 크기 FIFO로 연결한다.
- 장치 없이도 오프라인 추론과 프레임 어댑터를 검증할 수 있다.
- FIFO 오류, PortAudio 상태 플래그, 처리 시간 백분위수 등 실시간 안정성 지표를 수집한다.
- RNNoise 래퍼와 프레임 처리 계층이 분리되어 있어 향후 다른 모델용 구현으로 발전시키기 쉽다.

## 11. 알려진 제약과 개선이 필요한 부분

### 11.1 RNNoise 자체 지연

RNNoise는 48 kHz에서 480 samples, 즉 10 ms 단위로 처리한다. 현재 framed 및 rnnoise 모드는 출력 FIFO를 480 samples 무음으로 초기화하므로 어댑터만으로도 명시적인 10 ms 고정 지연이 존재한다. 여기에 장치와 드라이버 지연, RNNoise 내부 알고리즘 지연이 추가된다.

따라서 현재 RNNoise 경로는 엔드투엔드 10 ms 이하 달성용 최종 구조가 아니라, 실시간 시스템 엔지니어링을 검증하기 위한 기준선으로 보는 것이 정확하다.

### 11.2 콜백 내 직접 추론

현재 RNNoise 추론은 오디오 콜백 안에서 직접 실행된다. 구조는 단순하고 추가 스레드 지연이 없지만, 추론 시간이 콜백 마감 시간을 넘으면 곧바로 dropout으로 이어진다.

실제 장치 테스트에서 128-sample 모드가 불안정하다면 다음 두 방식을 비교해야 한다.

- SIMD 최적화 후 콜백 내 직접 추론 유지
- lock-free SPSC ring buffer를 이용해 추론을 고우선순위 worker thread로 이동

worker thread 방식은 콜백 안정성을 높일 수 있지만 큐잉과 동기화로 추가 지연이 생길 수 있으므로 측정으로 결정해야 한다.

### 11.3 GPU 사용의 고정 오버헤드

GTCRN처럼 매우 작은 모델은 GPU 계산 자체가 빠르더라도 CPU-GPU 전송, kernel launch, 동기화 시간이 전체 처리 시간을 지배할 수 있다. 따라서 GPU가 항상 CPU보다 빠르다고 가정해서는 안 된다.

다음 조건으로 CPU와 GPU를 비교해야 한다.

- batch size 1
- 고정 입력 shape
- 모델 상태를 실행 중 재할당하지 않음
- GPU buffer와 execution context 재사용
- 비동기 전송과 CUDA stream 사용 여부 비교
- 평균뿐 아니라 P95, P99, 최대 지연 비교

### 11.4 임펄스 측정과 음성 강화 모델

RNNoise는 임펄스를 음성이 아닌 잡음으로 판단해 억제할 수 있다. 따라서 AI 처리 경로의 지연 측정에는 임펄스 외에도 상관관계를 계산할 수 있는 chirp, MLS, PN sequence 또는 알려진 광대역 신호를 검토해야 한다.

### 11.5 장치와 클럭 문제

기본 입력 장치와 출력 장치가 서로 다른 물리 장치라면 각 장치가 서로 다른 클럭을 사용할 수 있다. 장시간 실행에서는 clock drift로 FIFO가 점차 비거나 넘칠 수 있다. 장치 조합별 장시간 테스트가 필요하며, 필요하면 sample-rate drift 보정 또는 공통 장치의 입출력을 사용해야 한다.

### 11.6 기존 측정 코드의 실시간 안전성

초기 지연 측정 파일 일부는 오디오 콜백 내부에서 `std::cout`을 사용한다. 콘솔 출력은 잠금과 느린 I/O를 발생시킬 수 있으므로 정밀 실험에서는 콜백 안에서 결과만 원자적 또는 고정 버퍼에 기록하고, 스트림 종료 뒤 출력하는 방식으로 수정해야 한다.

### 11.7 빌드 이식성

- vcpkg toolchain 경로가 `C:/vcpkg`로 고정되어 있어 다른 개발 환경에서는 설정이 필요하다.
- CMake의 `measure_latency_v1` 소스 경로 표기와 실제 파일 이름의 대소문자가 다를 수 있다. Windows에서는 동작하지만 대소문자를 구분하는 파일 시스템에서는 수정해야 한다.
- RNNoise의 현재 generic MSVC 경로는 SIMD 최적화가 비활성화되어 있다.

## 12. GTCRN 교체를 위한 개발 계획

RNNoise 통합이 안정화된 뒤 GTCRN을 다음 순서로 연구한다.

### 12.1 원본 모델 기준선 재현

- 공식 구현과 학습 설정 재현
- 파라미터 수, MACs, 음질 지표, 실시간 계수 측정
- PyTorch에서 batch 1 추론 시간 측정
- 모델의 look-ahead와 상태 의존성 확인

### 12.2 스트리밍 구조 분석

- 모든 convolution이 미래 프레임을 참조하는지 확인
- RNN 및 convolution 상태를 명시적으로 입출력하도록 변경
- 프레임마다 전체 과거 구간을 재계산하지 않도록 캐시 구성
- zero look-ahead causal 동작 검증

### 12.3 저지연 프런트엔드 재설계

- 원본 32 ms STFT 창과 16 ms hop 축소
- 2.5 ms, 5 ms 등 여러 hop 후보 비교
- 창 길이, 주파수 해상도, 음질 저하의 trade-off 실험
- 16 kHz 유지 후 resampling할지, 48 kHz 모델로 재학습할지 결정
- 전체 알고리즘 지연을 코드와 문서에 명시

### 12.4 모델 경량화

- 채널 수 축소
- depthwise separable convolution 검토
- hidden state 크기 축소
- structured pruning과 quantization 검토
- 음질 저하, 연산량, 메모리 사용량을 함께 기록

### 12.5 배포 런타임 비교

- PyTorch 기준선
- ONNX Runtime CPU
- ONNX Runtime CUDA
- TensorRT FP16 및 필요 시 INT8
- CPU SIMD 경로

각 런타임에서 모델 추론 시간뿐 아니라 입력 준비, 메모리 전송, 동기화, 출력 후처리를 포함한 단계별 시간을 측정한다.

### 12.6 파이프라인 교체

현재 `FramedRnnoiseProcessor`는 RNNoise에 특화되어 있다. GTCRN 통합 전 다음과 같은 공통 처리 계약으로 일반화하는 것이 좋다.

```text
initialize(sampleRate, channels, frameSize)
reset()
process(inputFrame, outputFrame)
algorithmicLatencySamples()
```

RNNoise와 GTCRN이 동일한 측정 실행기에서 raw/framed/model 모드로 비교될 수 있도록 프레임 어댑터와 모델 구현을 분리한다.

## 13. 다음 작업 우선순위

완료된 기반 작업은 다음과 같다.

1. C++ causal Streaming STFT/ISTFT 및 Python 동등성 검증
2. C++ Streaming STFT → `GtcrnOnnxEnhancer` → Streaming ISTFT 연결
3. 48 kHz↔16 kHz 고정 3:1 Streaming 리샘플러와 필터 특성 검증
4. 128-sample callback을 모사하는 동기식 전체 GTCRN 파이프라인 검증
5. Callback/worker thread 연결용 lock-free SPSC audio block queue와 동시성 검증

현재 시점의 작업 우선순위는 다음과 같다.

1. 두 SPSC queue와 GTCRN worker의 시작·정지·reset을 관리하는 비동기 processor를 구현한다.
2. 2.6667 ms 주기로 input callback을 공급하고 output queue를 소비하는 실제 시간 pacing 테스트를 작성한다.
3. Queue overflow/underflow, 수위, worker 처리시간, callback jitter와 deadline miss를 함께 기록한다.
4. WASAPI 독점·이벤트 모드 실행기에 비동기 GTCRN 경로를 연결한다.
5. 실제 장치에서 30초, 120초, 10분 1회, 10분 연속 5회 안정성 테스트를 수행한다.
6. 16 ms hop과 32 ms window를 축소한 저지연 frontend를 설계하고 필요 시 GTCRN을 재학습한다.
7. RNNoise와 GTCRN을 동일한 장치·입력·지연 조건에서 음질과 안정성 기준으로 비교한다.

물리적 루프백 기반 엔드투엔드 지연 측정은 현재 구현 순서에서 제외했으며, 적절한 입출력 연결 환경이 준비된 뒤 별도 단계로 수행한다.

## 14. 단계별 완료 기준

### RNNoise 통합 완료 기준

- 480 및 128 samples 설정에서 장치 형식 지원 여부가 명확히 기록됨
- raw, framed, rnnoise 모드가 반복 실행에서 안정적으로 동작함
- FIFO overflow/underflow와 PortAudio underrun/overrun이 허용 범위 내임
- 처리 시간 P99와 최대값이 콜백 시간 예산을 만족함
- 물리적 엔드투엔드 지연이 측정됨
- 음질과 잡음 억제 효과가 주관적·객관적으로 기록됨

### GTCRN 연구 완료 기준

- causal, zero-look-ahead 스트리밍 동작이 검증됨
- 알고리즘 지연이 샘플 단위로 계산되어 있음
- CPU와 GPU에서 엔드투엔드 처리 시간 백분위수가 측정됨
- RNNoise와 동일한 실시간 실행 조건에서 안정성 및 음질이 비교됨
- 모델 교체 후에도 오디오 콜백의 실시간 안전성이 유지됨

## 15. 현재 상태 요약

현재 프로젝트는 PortAudio/WASAPI 기반 48 kHz, stereo, PCM16 입출력과 RNNoise 기준선 통합을 완료했다. 128-sample callback에서 raw, framed, rnnoise 모드를 실제 장치로 실행했고, 120초 동안 PortAudio와 내부 FIFO 오류 없이 동작했다. RNNoise P99는 0.4449 ms, 최대값은 1.2706 ms로 2.6667 ms callback 예산 안에 들어왔다.

GTCRN은 재현 가능한 Conda 환경에서 Offline, PyTorch 상태 캐시 Streaming, ONNX 모델 Streaming, 파형 블록 Streaming STFT→ONNX→ISTFT, 고해상도 타이머 기반 real-time pacing까지 검증했다. ONNX 파형 Streaming은 전체 평균 1.1042 ms, P99 1.7972 ms였고 6,110프레임에서 deadline miss가 없었다. 10분 연속 5회 pacing에서는 4회 PASS, 1회 FAIL을 기록했으며, 총 187,500프레임 중 deadline miss 2회와 playback underflow 1회가 발생했다.

GTCRN ONNX C++ 통합에서는 Python과 동일한 611개 스펙트럼 프레임을 10회 처리했다. C++ 평균 추론시간은 1.0153 ms, P99는 1.2831 ms, 최대값은 1.8558 ms였으며 deadline miss는 0/6,110이었다. 모든 출력 프레임과 최종 `conv_cache`, `tra_cache`, `inter_cache`가 Python 결과와 오차 0으로 일치했다.

현재 C++에서는 Streaming STFT/ISTFT, 48↔16 kHz 리샘플링, ONNX GTCRN과 48 kHz 파형 입출력을 잇는 동기식 전체 경로까지 검증했다. 실제 음성 10회 반복에서 full callback P99는 1.1426 ms였지만 최대 3.0549 ms와 deadline miss 1/36,640이 관찰되었다. 따라서 ONNX 추론을 callback 밖으로 옮기기 위한 lock-free SPSC block queue를 구현하고 100만 block 동시 전송 무결성까지 확인했다. 아직 남은 핵심 시스템 작업은 이 queue를 실제 GTCRN worker와 결합하고 pacing 및 WASAPI 장치 환경에서 안정성을 검증하는 것이다. 또한 현재 GTCRN은 16 ms hop과 32 ms window를 사용하므로 추론시간이 짧더라도 이 설정 그대로는 10 ms 이하 엔드투엔드 목표를 충족할 수 없다.

## 16. 2026-08-14 이후 주요 개발 업데이트

- 업데이트 작성 시각: 2026-08-23 02:56:20 KST (UTC+09:00)

### 16.1 실제 장치 형식 통일과 RNNoise 검증

초기 WASAPI 독점 스트림은 48 kHz mono float 형식을 요청했지만 Realtek 장치가 해당 조합을 지원하지 않아 `Invalid sample rate` 오류가 발생했다. 장치 제어판에서 확인한 실제 형식에 맞춰 프로젝트의 입출력 경로를 다음과 같이 통일했다.

| 구간 | 형식 |
|---|---|
| WASAPI 장치 입출력 | 48 kHz, stereo, signed 16-bit PCM |
| RNNoise 내부 처리 | 48 kHz, mono float |
| 입력 변환 | stereo PCM16을 mono float로 downmix |
| 출력 변환 | 처리된 mono float를 stereo PCM16으로 복제 |

실제 장치에서 480-sample callback을 사용해 raw, framed, rnnoise 모드를 각각 10초 실행했다. 모든 모드에서 PortAudio 입력·출력 오류와 내부 FIFO 오류가 0회였다. RNNoise 평균 처리시간은 0.345932 ms, P99는 0.5365 ms, 최대값은 1.2095 ms였다.

이후 callback 크기를 128 samples, 약 2.6667 ms로 줄여 동일한 모드를 실행했다. 10초 RNNoise 결과는 P99 0.4632 ms, 최대 0.7437 ms였으며 장치 및 FIFO 오류가 없었다.

128-sample 설정의 120초 안정성 테스트에서도 raw, framed, rnnoise 모드가 모두 완료됐다. RNNoise 결과는 다음과 같다.

| 항목 | 결과 |
|---|---:|
| 평균 | 0.333984 ms |
| P50 | 0.323900 ms |
| P95 | 0.364500 ms |
| P99 | 0.444900 ms |
| 최대 | 1.270600 ms |
| PortAudio 입력·출력 오류 | 0 / 0 |
| 내부 FIFO overflow/underflow | 0 / 0 |

최대 처리시간은 2.6667 ms callback 예산의 약 47.6%였으며, 120초 동안 지속적인 성능 저하나 FIFO 누적은 관측되지 않았다. 다만 PortAudio가 보고한 입력·출력 지연의 단순 합은 약 45.3333 ms로, 모델 연산보다 장치·드라이버 버퍼가 더 큰 병목이었다. 이 값은 물리적으로 측정한 왕복 지연은 아니다.

### 16.2 GTCRN 선정과 재현 환경 구성

RNNoise를 시스템 기준선으로 유지하면서 최종 음질 향상 후보로 GTCRN을 선정했다. 선정 근거는 다음과 같다.

- 공식 구현과 사전 학습 체크포인트를 재현할 수 있다.
- 파라미터 수가 48,245개로 작다.
- convolution, TRA, inter-RNN 상태를 캐시하는 causal streaming 구조를 제공한다.
- ONNX 모델이 제공되어 C++ 배포 경로를 구성할 수 있다.
- RNNoise보다 복잡한 음성 강화 모델을 사용하면서도 단일 프레임 실시간 처리 가능성을 검토할 수 있다.

Windows에서 다음 Conda 환경을 구성했다.

| 항목 | 버전 |
|---|---|
| Conda 환경 | `gtcrn-repro-clean` |
| Python | 3.10.20 |
| NumPy | 1.24.4 |
| PyTorch | 1.11.0+cu113 |
| CUDA Runtime | 11.3 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| ONNX Runtime | 1.15.1 CPU |
| GTCRN commit | `502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73` |

NumPy 2.x와 PyTorch 1.11의 ABI 충돌을 해결하기 위해 NumPy를 1.24.4로 고정했다. GTCRN 소스는 `third_party/gtcrn` Git submodule로 연결하고 실험 코드는 `experiments/gtcrn`에 분리했다.

### 16.3 GTCRN Offline 및 PyTorch Streaming 기준선

약 9.768875초 길이의 `baseline_mix.wav`를 이용해 Offline CPU/CUDA 기준선을 측정했다.

| 구분 | CPU | CUDA |
|---|---:|---:|
| 전체 처리 평균 | 294.072 ms | 71.981 ms |
| RTF | 0.030103 | 0.007368 |

전체 음원을 한 번에 처리하는 Offline 환경에서는 CUDA가 CPU보다 약 4.09배 빨랐다. 그러나 이 결과는 여러 시간 프레임을 한 번에 처리한 처리량이며 단일 프레임 실시간 지연을 의미하지 않는다.

상태 캐시를 유지하는 PyTorch Streaming에서는 611프레임을 10회 반복해 총 6,110프레임을 측정했다.

| 장치 | 평균 | P99 | 최대 | Deadline miss |
|---|---:|---:|---:|---:|
| CPU | 8.109 ms | 11.535 ms | 31.625 ms | 12 / 6,110 |
| CUDA | 8.379 ms | 12.596 ms | 22.711 ms | 10 / 6,110 |

두 환경 모두 P99는 16 ms hop budget 안에 있었지만 드문 deadline miss가 발생했다. 작은 프레임을 하나씩 처리할 때는 GPU의 전송 및 kernel 실행 오버헤드 때문에 CPU가 평균과 P99에서 더 빨랐다. 따라서 초기 실시간 배포 기준은 ONNX Runtime CPU로 결정했다.

동일한 Streaming 체크포인트를 사용한 전체 스펙트럼 처리와 프레임별 상태 캐시 처리 결과는 설정된 허용 오차 안에서 일치했다. 이를 통해 causal 상태 전달 구조가 정상임을 확인했다.

### 16.4 ONNX 파형 블록 Streaming 검증

`gtcrn_onnx_audio_streaming_test.py`에서 WAV 입력을 256 samples씩 공급하고 다음 전체 경로를 구현했다.

```text
16 kHz mono waveform block
  → causal Streaming STFT
  → ONNX Runtime GTCRN
  → Streaming ISTFT와 overlap-add
  → enhanced waveform block
```

611개 블록을 10회 반복한 결과는 다음과 같다.

| 처리 구간 | 평균 |
|---|---:|
| 입력 버퍼 | 0.0015 ms |
| Streaming STFT | 0.0117 ms |
| ONNX GTCRN | 1.0495 ms |
| Streaming ISTFT | 0.0399 ms |
| 전체 프레임 | 1.1042 ms |

| 전체 평균 | P50 | P95 | P99 | 최대 | Deadline miss |
|---:|---:|---:|---:|---:|---:|
| 1.1042 ms | 1.0661 ms | 1.2454 ms | 1.7972 ms | 2.1452 ms | 0 / 6,110 |

Causal Streaming STFT와 batch `center=false` 기준의 최대 오차는 `3.8146973e-06`, identity STFT/ISTFT 파형 최대 오차는 `5.9604645e-08`이었다. 출력 길이와 유한값 검사도 통과했다.

### 16.5 Real-time pacing 및 장시간 안정성

파일을 가능한 빠르게 처리하는 테스트와 실제 시간 간격을 모사하는 테스트를 분리하기 위해 producer-worker 구조의 `gtcrn_onnx_realtime_pacing_test.py`를 구현했다. Windows 기본 `time.sleep`의 큰 scheduling jitter 문제를 해결하기 위해 고해상도 Waitable Timer와 절대 예정 시각 기반 pacing을 적용했다.

30초 1회 테스트는 1,875프레임을 모두 처리했으며 worker 전체 P99 2.9246 ms, 최대 4.2434 ms, deadline miss와 playback underflow 0회로 통과했다.

10분 단독 테스트도 37,500프레임을 모두 처리했고 worker 전체 P99 3.8985 ms, 최대 6.6698 ms, deadline miss와 underflow 0회로 통과했다.

10분 연속 5회 결과는 다음과 같다.

| 항목 | 결과 |
|---|---:|
| 총 처리 프레임 | 187,500 |
| PASS | 4 / 5회 |
| Worker 평균의 5회 평균 | 1.5101 ms |
| Worker P99 범위 | 4.3834~4.5385 ms |
| 전체 Worker 최대 | 17.6548 ms |
| Deadline miss | 2 / 187,500, 약 0.001067% |
| Playback underflow | 1 / 187,500, 약 0.000533% |
| Input/Output queue overflow | 0 / 0 |

실패한 한 회차에서는 callback jitter 최대 12.8274 ms, ONNX 추론 최대 17.2923 ms, worker 전체 최대 17.6548 ms가 같은 구간에서 발생했다. 평균과 P99 처리량은 충분하지만 Windows/Python scheduling 또는 순간적인 시스템 선점에 의한 희귀 outlier가 남아 있어 hard real-time 안정성이 입증된 상태는 아니다.

### 16.6 GTCRN ONNX C++ 추론 통합

Python에서 검증한 ONNX 모델을 C++로 옮기기 위해 다음 구성요소를 추가했다.

- `GtcrnOnnxEnhancer`: ONNX 세션, 모델 계약, 입력 프레임 및 상태 캐시 관리
- `gtcrn_onnx_offline_test`: 워밍업, 반복 추론, 백분위수, deadline 및 Python 기준 데이터 비교
- CMake의 `gtcrn_onnx_enhancer`와 `gtcrn_onnx_offline_test` 대상
- 공식 ONNX Runtime 1.15.1 Windows x64 C++ 패키지 연결

네이티브 ONNX Runtime 패키지는 로컬 빌드 의존성이므로 `.gitignore`에서 제외했다. CMake는 기본 경로 외에 `ONNXRUNTIME_ROOT`를 지정할 수 있으며 실행 파일 옆으로 필요한 DLL을 자동 복사한다.

Python에서 생성한 동일한 611개 스펙트럼 프레임과 최종 기준 캐시를 사용한 C++ 결과는 다음과 같다.

| 항목 | 결과 |
|---|---:|
| 반복 횟수 | 10 |
| 총 측정 프레임 | 6,110 |
| 평균 | 1.0153 ms |
| P50 | 0.9963 ms |
| P95 | 1.1173 ms |
| P99 | 1.2831 ms |
| 최대 | 1.8558 ms |
| RTF | 0.0635 |
| Deadline miss | 0 / 6,110 |
| Python/C++ 최대·평균·RMS 오차 | 0 / 0 / 0 |
| 출력 및 캐시 유한값 검사 | 통과 |
| 최종 결과 | PASS |

비교에는 모든 GTCRN 출력 스펙트럼과 마지막 프레임 처리 후의 `conv_cache`, `tra_cache`, `inter_cache`가 포함됐다. 오차가 모두 0이므로 C++의 입력 배열 순서, 복소수 표현, 캐시 초기화 및 프레임 간 상태 전달이 Python ONNX 구현과 동일함을 확인했다.

전체 Release 빌드와 기존 `rnnoise_offline_test`, `rnnoise_pipeline_test`도 다시 실행해 모두 통과했다. 따라서 GTCRN CMake 대상 추가가 기존 RNNoise 빌드와 테스트를 손상하지 않았다.

### 16.7 현재 남아 있는 핵심 과제

이 절은 2026-08-23 02:56:20 시점에 작성되었으며, 당시 남아 있던 Streaming STFT/ISTFT, 리샘플러와 파형 전체 경로는 이후 구현 및 검증을 완료했다. 최신 상태와 남은 과제는 아래 17절을 기준으로 한다.

## 17. GTCRN C++ 전체 스트리밍 경로 및 SPSC 기반 작업 업데이트

- 업데이트 작성 시각: 2026-08-23 18:24:15 KST (UTC+09:00)

### 17.1 C++ Streaming STFT/ISTFT 검증

16 kHz, FFT 512, hop 256, sqrt-Hann 조건의 causal Streaming STFT/ISTFT를 C++로 구현하고 Python 기준 데이터와 비교했다. 611프레임을 10회 반복한 결과 production pipeline P99는 1.1664 ms, 최대값은 1.8269 ms였고 deadline miss는 0/6,110이었다.

| 비교 항목 | 최대 오차 |
|---|---:|
| Python/C++ STFT | `1.90734863e-06` |
| Python/C++ identity waveform | `8.94069672e-08` |
| Python/C++ enhanced waveform | `8.94069672e-08` |
| Reset 재현성 | `0` |

모든 값이 설정한 허용 오차 안에 들어왔으며 C++ frontend, ONNX 상태 전달 및 overlap-add가 Python 파형 Streaming 구현과 동등함을 확인했다.

### 17.2 48 kHz↔16 kHz Streaming 리샘플러

장치의 48 kHz 오디오와 GTCRN의 16 kHz 입력을 연결하기 위해 127-tap Blackman-windowed sinc 기반 고정 3:1 Streaming 리샘플러를 구현했다. 128-frame callback 입력은 43/43/42개의 16 kHz sample 생성 패턴을 반복한다.

| 항목 | 결과 |
|---|---:|
| 입력/다운샘플/왕복 sample | 96,000 / 32,000 / 96,000 |
| 방향별 FIR 지연 | 1.3125 ms |
| 10 kHz stopband gain | -81.9413 dB |
| 왕복 RMS 오차 | `1.45799738e-04` |
| 리샘플링 P99 | 0.0211 ms |
| Deadline miss | 0 / 7,500 |

Block 연속성, backpressure, reset, impulse latency, DC gain, 통과대역·저지대역과 유한값 검사가 모두 통과했다.

### 17.3 실제 음성 기반 동기식 전체 GTCRN 파이프라인

`GtcrnStreamingPipeline`에서 다음 경로를 하나의 C++ 상태 유지형 처리기로 연결했다.

```text
48 kHz mono float callback block
  → 48/16 kHz Streaming downsampler
  → 256-sample model FIFO
  → causal Streaming STFT
  → GTCRN ONNX Runtime CPU
  → Streaming ISTFT
  → 16/48 kHz Streaming upsampler
  → 48 kHz output FIFO
```

실제 음성을 변환한 `baseline_mix_48k_mono_float32.bin`을 128-sample callback 단위로 공급했다. 1회 실행에서는 deadline miss가 없었고, 10회 reset 반복에서는 다음 결과를 얻었다.

| 항목 | 10회 결과 |
|---|---:|
| 측정 callback | 36,640 |
| 처리 GTCRN frame | 6,100 |
| FIFO overflow/underflow | 0 / 0 |
| Reset 최대 오차 | 0 |
| ONNX P99 / 최대 | 1.2355 / 2.9715 ms |
| Full callback P99 / 최대 | 1.1426 / 3.0549 ms |
| Deadline miss | 1 / 36,640, 약 0.0027% |

파형 구조, sample 수, startup silence, identity round-trip, reset 재현성, GTCRN 출력 변화 및 유한값 검사가 모두 통과했다. 다만 드문 ONNX outlier가 2.6667 ms callback budget을 한 번 초과했기 때문에 동기식 구조는 기준선으로만 유지하고 callback/worker 분리 구조로 진행한다.

### 17.4 Lock-free SPSC audio block queue 구현 및 검증

`src/audio/spsc_audio_block_queue.h`에 고정 크기 header-only `SpscAudioBlockQueue<BlockFrames, CapacityBlocks>`를 구현했다. 현재 실시간 기본 형식은 128 samples × 16 blocks이며 48 kHz 기준 최대 42.6667 ms의 block 데이터를 보관할 수 있다.

주요 설계 조건은 다음과 같다.

- producer 한 개와 consumer 한 개만 접근하는 SPSC 계약
- mutex, condition variable와 처리 중 동적 메모리 할당 없음
- full/empty에서 대기하지 않고 즉시 `false` 반환
- 단조 증가 read/write position과 전체 16개 slot 사용
- acquire/release memory ordering으로 slot publish와 재사용 동기화
- read/write atomic을 별도 64-byte cache line에 배치해 false sharing 완화
- `tryPush`, `tryPop`, `tryPushSilence`, `tryDiscard`, 상태 snapshot 및 `clear` 제공
- `clear`는 producer와 consumer가 모두 정지한 control 구간에서만 호출

`spsc_audio_block_queue_test.cpp`는 초기 상태, nullptr, full, FIFO, ring wrap-around, silence, discard, clear/reuse와 실제 두 thread 동시 전송을 검사한다. Release 빌드에서 100만 block을 추가 검증한 결과는 다음과 같다.

| 항목 | 결과 |
|---|---:|
| Block 형식 | 128 float samples |
| Queue 용량 | 16 blocks / 2,048 samples |
| 동시 전송 | 1,000,000 blocks / 128,000,000 samples |
| Producer/consumer position | 1,000,000 / 1,000,000 |
| 종료 시 queue 크기 | 0 |
| 관측 최대 수위 | 16 / 16 blocks |
| 데이터 mismatch | 0 |
| Timeout | 0 |
| 테스트 소요시간 | 301.678 ms |
| 최종 판정 | PASS |

Producer full retry 389,668회와 consumer empty retry 8,101회는 non-blocking queue에서 두 thread의 순간 속도 차이로 발생한 정상 재시도이며 데이터 손실이나 overflow/underflow를 의미하지 않는다. 최대 수위가 16에 도달한 상태에서도 기존 block이 덮어써지지 않았고 모든 sample이 정확한 순서로 전달되었다.

### 17.5 현재 상태와 바로 다음 단계

현재까지 callback/worker 분리에 필요한 queue primitive 자체는 검증됐다. 아직 queue와 `GtcrnStreamingPipeline`을 실제 별도 thread로 연결한 것은 아니다. 바로 다음 작업은 다음과 같다.

1. 48 kHz input/output SPSC queue 두 개와 `GtcrnStreamingPipeline`을 소유하는 비동기 processor를 구현한다.
2. Control thread에서 worker 생성·정지·join·reset 순서를 명확히 관리한다.
3. Output queue에 초기 safety block을 넣고 underflow 시 silence를 출력하는 정책을 구현한다.
4. 2.6667 ms 실제 시간 pacing에서 queue 수위, overflow/underflow, worker 처리시간과 callback deadline을 검증한다.
5. Pacing 검증 후 WASAPI 독점·이벤트 모드의 실제 입력 callback과 출력 경로에 연결한다.
6. 30초, 120초, 10분 안정성 테스트 후 16 ms hop 축소 및 모델 재학습 단계로 진행한다.

물리적 왕복 지연 측정은 현재 단계에서 수행하지 않으며, 장치 연결 환경이 준비된 뒤 별도로 진행한다.
