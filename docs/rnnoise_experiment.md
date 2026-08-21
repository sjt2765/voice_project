# RNNoise 실험 실행 순서

이 실험의 목적은 RNNoise를 최종 모델로 확정하는 것이 아니라, WASAPI 실시간
오디오 경로에 AI 처리기를 넣고 지연·안정성 측정 체계를 검증하는 것이다.

## 구성

- RNNoise: 공식 v0.2, 기본 모델 포함
- 장치 입출력 포맷: 48kHz, 16-bit PCM, 2채널 우선(모노 장치는 1채널 대체)
- RNNoise 내부 포맷: 48kHz, 모노, float `-1~1`
- RNNoise 프레임: 480샘플(10ms)
- WASAPI: 독점 모드, 이벤트 구동, Pro Audio 우선순위
- 실행 모드:
  - `raw`: 프레임 누적 없는 즉시 루프백
  - `framed`: 480샘플을 누적한 뒤 처리 없이 출력
  - `rnnoise`: 480샘플을 누적하여 RNNoise 처리 후 출력

`raw`, `framed`, `rnnoise`를 비교하면 WASAPI 지연, 프레이밍 지연, RNNoise
처리 영향을 분리해서 볼 수 있다.

## 1. Release 빌드

```powershell
cmake -S . -B build
cmake --build build --config Release
```

실시간 지연을 평가할 때는 Debug가 아니라 Release 실행 파일을 사용한다.

## 2. 오디오 장치 없이 RNNoise 검증

```powershell
.\build\Release\rnnoise_offline_test.exe
.\build\Release\rnnoise_pipeline_test.exe
```

첫 번째 프로그램은 합성 신호 200프레임을 처리하여 출력 유효성과 P50/P95/P99
처리시간을 확인한다. 두 번째 프로그램은 480·128프레임 콜백을 시뮬레이션하여
다음을 검증한다.

- `raw` 출력이 입력과 동일함
- `framed` 출력이 정확히 480샘플 지연됨
- RNNoise 출력에 NaN/Inf가 없음
- 내부 FIFO overflow/underflow가 없음

### 2.1 최신 RNNoise 오프라인 실행 결과

- 기록일: 2026-08-13
- 대상: `rnnoise_offline_test`
- 입력: 프로그램이 생성한 2초 길이의 합성 신호
- 오디오 조건: 48kHz, 모노, 480샘플 단위

```text
RNNoise frame size: 480 samples
Synthetic frames: 200
Input RMS: 0.146676
Output RMS: 0.133802
Average VAD probability: 0.998241
Inference P50: 334.2 us
Inference P95: 362.8 us
Inference P99: 455.2 us
Inference max: 699.3 us
RNNoise synthetic validation passed.
```

#### 기본 처리 결과

- RNNoise가 요구하는 프레임 크기 480샘플을 정상적으로 확인했다.
- 48kHz에서 480샘플은 10ms이며, 200프레임은 총 2초의 오디오에 해당한다.
- RNNoise 상태 생성, 기본 모델 로드, 입력 정규화, 프레임 추론 및 출력 복원이
  모두 완료되었다.
- 출력에서 NaN/Inf가 발견되지 않았으며, 출력 에너지가 0이 아니므로 테스트의
  유효성 검사를 통과했다.

#### RMS와 VAD 해석

| 항목 | 값 | 해석 |
|---|---:|---|
| 입력 RMS | 0.146676 | RNNoise 처리 전 합성 신호의 평균적인 크기 |
| 출력 RMS | 0.133802 | RNNoise 처리 후 신호의 평균적인 크기 |
| 출력/입력 RMS | 약 0.912 | 출력 진폭 RMS가 약 8.8% 감소 |
| RMS 변화 | 약 -0.8dB | 일부 신호 성분이 억제되었음을 의미 |
| 평균 VAD 확률 | 0.998241 | 합성 신호를 거의 모든 프레임에서 음성 존재로 판단 |

RMS 감소만으로 실제 잡음 제거 품질을 판단할 수는 없다. 잡음뿐 아니라 원하는
신호가 함께 감소해도 RMS는 작아질 수 있다. 또한 현재 입력은 실제 사람의 음성이
아닌 220Hz·440Hz 성분과 인공 잡음의 조합이므로, 높은 VAD 값은 VAD 정확도나 실제
음성 품질을 증명하지 않는다.

#### 추론 시간 해석

RNNoise는 10ms마다 480샘플 한 프레임을 처리해야 한다. 측정된 시간을 프레임의
10ms 시간 예산과 비교하면 다음과 같다.

| 지표 | 측정 시간 | 10ms 프레임 예산 사용률 |
|---|---:|---:|
| P50 | 334.2us, 0.3342ms | 약 3.34% |
| P95 | 362.8us, 0.3628ms | 약 3.63% |
| P99 | 455.2us, 0.4552ms | 약 4.55% |
| 최대 | 699.3us, 0.6993ms | 약 6.99% |

- P50은 전체 200프레임 중 절반이 334.2us 이내에 처리되었다는 뜻이다.
- P95는 95%, P99는 99%의 프레임이 각각 해당 시간 이내에 처리되었다는 뜻이다.
- 측정된 최대 추론 시간은 0.6993ms로, RNNoise 10ms 프레임 시간의 약 7%이다.
- 순수 RNNoise 연산의 최대 실시간 계수는 약 `0.6993 / 10 = 0.07`이다. 실시간
  계수가 1보다 작으므로 오프라인 측정상 실시간보다 충분히 빠르다.

128샘플 WASAPI 콜백의 주기는 약 2.667ms다. 최대 RNNoise 추론 시간 0.6993ms는
이 주기의 약 26.2%이며, 단순 계산상 약 1.97ms의 시간이 남는다. 따라서 현재
결과만 보면 128샘플 콜백 안에서 RNNoise를 실행할 가능성이 높다.

다만 오프라인 측정에는 WASAPI·PortAudio 콜백, FIFO 처리, 메모리 복사, 장치
드라이버 및 운영체제 스케줄링 비용이 포함되지 않는다. 그러므로 이 결과만으로
128샘플 실시간 스트림의 안정성이나 엔드투엔드 지연을 확정할 수 없다.

#### 현재 결과가 검증한 범위

- RNNoise 정적 라이브러리와 C++ 래퍼가 정상적으로 동작함
- 480샘플 입력 및 출력 변환이 정상적으로 수행됨
- 200프레임 처리 중 비정상적인 부동소수점 출력이 발생하지 않음
- 오프라인 환경에서 순수 RNNoise 추론 시간이 실시간 처리 예산보다 짧음

#### 아직 검증하지 않은 범위

- 실제 음성에서의 잡음 제거 품질과 음성 왜곡
- WASAPI 입력·출력 장치 지연
- PortAudio callback의 overflow/underflow 발생 여부
- 128샘플 콜백에서의 P99 및 최대 처리 시간
- FIFO를 포함한 실시간 파이프라인 안정성
- 실제 음향 입력부터 출력까지의 엔드투엔드 지연

다음 확인 단계는 `rnnoise_pipeline_test`를 실행하여 480·128샘플 콜백 경계와
FIFO 동작을 검증하는 것이다.

```powershell
.\build\Release\rnnoise_pipeline_test.exe
```

### 2.2 RNNoise 프레임 파이프라인 실행 결과

- 기록일: 2026-08-13
- 대상: `rnnoise_pipeline_test`
- 입력: 프로그램 내부에서 생성한 48,000샘플, 300Hz 정현파
- 테스트 길이: 48kHz 기준 1초
- 오디오 장치 사용 여부: 사용하지 않음

```text
Mode=raw, callbackFrames=480, processedFrames=0, fifoOverflow=0, fifoUnderflow=0: PASS
Mode=framed, callbackFrames=480, processedFrames=100, fifoOverflow=0, fifoUnderflow=0: PASS
Mode=rnnoise, callbackFrames=480, processedFrames=100, fifoOverflow=0, fifoUnderflow=0: PASS
Mode=raw, callbackFrames=128, processedFrames=0, fifoOverflow=0, fifoUnderflow=0: PASS
Mode=framed, callbackFrames=128, processedFrames=100, fifoOverflow=0, fifoUnderflow=0: PASS
Mode=rnnoise, callbackFrames=128, processedFrames=100, fifoOverflow=0, fifoUnderflow=0: PASS
```

#### 조합별 결과

| 콜백 크기 | 모드 | 처리 프레임 | FIFO overflow | FIFO underflow | 결과 |
|---:|---|---:|---:|---:|---|
| 480 | `raw` | 0 | 0 | 0 | PASS |
| 480 | `framed` | 100 | 0 | 0 | PASS |
| 480 | `rnnoise` | 100 | 0 | 0 | PASS |
| 128 | `raw` | 0 | 0 | 0 | PASS |
| 128 | `framed` | 100 | 0 | 0 | PASS |
| 128 | `rnnoise` | 100 | 0 | 0 | PASS |

#### `processedFrames` 해석

테스트 입력은 총 48,000샘플이고 RNNoise 프레임 크기는 480샘플이다.

```text
48,000 / 480 = 100프레임
```

- `raw` 모드는 입력을 즉시 출력으로 복사하고 480샘플 프레임을 만들지 않으므로
  `processedFrames=0`이 정상이다.
- `framed` 모드는 입력을 480샘플 단위로 조립한 후 그대로 복사하므로
  `processedFrames=100`이 정상이다.
- `rnnoise` 모드는 조립한 480샘플을 RNNoise로 처리하므로
  `processedFrames=100`이 정상이다.

#### 480샘플 콜백 결과

480샘플 콜백은 RNNoise 프레임 크기와 정확히 일치한다. 콜백마다 프레임 하나가
완성되는 단순한 조건에서 raw 복사, 480샘플 고정 지연, RNNoise 처리 및 FIFO
입출력이 모두 정상적으로 동작했다.

#### 128샘플 콜백 결과

128샘플 콜백은 RNNoise의 480샘플 프레임과 경계가 일치하지 않는다.

```text
128 + 128 + 128 + 96 = 480
```

한 프레임을 완성하고 남은 샘플을 다음 프레임으로 이어가야 하는 조건에서도
100개의 프레임이 정확히 처리되었다. 따라서 128샘플 입력을 480샘플 RNNoise
프레임으로 조립하는 로직과 출력 FIFO의 샘플 순서가 정상임을 확인했다.

#### FIFO 결과

모든 조합에서 다음 결과를 얻었다.

```text
fifoOverflow=0
fifoUnderflow=0
```

- overflow가 0이므로 처리 결과를 출력 FIFO에 저장할 공간이 부족한 경우가 없었다.
- underflow가 0이므로 출력에 필요한 샘플이 FIFO에 없는 경우가 없었다.
- framed 모드의 PASS는 출력이 정확히 480샘플의 초기 무음 뒤에 입력과 동일한
  순서로 나왔다는 것도 의미한다.
- rnnoise 모드의 PASS는 처리된 모든 출력 샘플이 NaN이나 Inf가 아닌 유한한
  값이었다는 것을 의미한다.

#### 종합 판단

다음 구성요소가 장치 없는 시뮬레이션 환경에서 정상적으로 연결되었다.

```text
가상 callback 입력
  -> FramedRnnoiseProcessor
  -> 480샘플 입력 프레임 조립
  -> framed bypass 또는 RNNoise 처리
  -> FixedAudioFifo
  -> 가상 callback 출력
```

480·128샘플 콜백의 raw, framed, rnnoise 여섯 조합이 모두 통과했으므로 RNNoise
프레임 어댑터와 고정 크기 FIFO의 기본 동작은 정상이라고 판단한다.

이 프로그램은 실제 PortAudio/WASAPI 스트림을 열지 않으므로 실행 중 소리가
들리지 않는 것이 정상이다. 또한 이번 결과는 실제 장치의 callback scheduling,
PortAudio overflow/underflow, 음질, 청감 지연 또는 엔드투엔드 지연을 검증하지
않는다.

다음 단계에서는 반드시 헤드폰을 착용하고 480샘플 실시간 raw 모드부터 장치
연결을 확인한다.

```powershell
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode raw --seconds 10
```

### 2.3 48kHz/16-bit PCM 스테레오 변환 추가 후 검증

장치 형식을 48kHz, 16-bit PCM으로 통일하고 스테레오 장치 버퍼와 모노 RNNoise
사이의 변환 테스트를 추가했다.

```text
PCM16 스테레오 입력
  -> 좌우 채널 평균
  -> 모노 float(-1~1)
  -> raw/framed/RNNoise 처리
  -> PCM16 변환
  -> 좌우 출력 채널에 동일하게 복제
```

기존 모노 float 여섯 조합과 새 PCM16 스테레오 여섯 조합이 모두 PASS했다.

```text
PCM16Stereo mode=raw, callbackFrames=480: PASS
PCM16Stereo mode=framed, callbackFrames=480: PASS
PCM16Stereo mode=rnnoise, callbackFrames=480: PASS
PCM16Stereo mode=raw, callbackFrames=128: PASS
PCM16Stereo mode=framed, callbackFrames=128: PASS
PCM16Stereo mode=rnnoise, callbackFrames=128: PASS
```

모든 조합에서 FIFO overflow/underflow는 0이었다. 이 결과로 interleaved 스테레오
PCM16 downmix, RNNoise 모노 처리, mono-to-stereo 복제 및 128/480 프레임 경계가
장치 없는 환경에서 정상임을 확인했다.

## 3. 실제 RAW 파일 오프라인 처리

입력 형식은 48kHz, 모노, signed 16-bit little-endian RAW PCM이다.

```powershell
.\build\Release\rnnoise_offline_test.exe noisy.raw enhanced.raw
```

WAV 파일은 헤더가 있으므로 그대로 넣지 않는다. FFmpeg가 설치되어 있다면 WAV를
RAW로 변환할 수 있다.

```powershell
ffmpeg -i noisy.wav -ar 48000 -ac 1 -f s16le noisy.raw
ffmpeg -f s16le -ar 48000 -ac 1 -i enhanced.raw enhanced.wav
```

## 4. 480프레임 실시간 기준 실험

반드시 헤드폰을 착용한다. 스피커를 사용하면 큰 음향 피드백이 발생할 수 있다.

먼저 `--probe`로 독점 장치 형식만 검사한다. 이 옵션은 오디오 스트림을 시작하지
않으므로 소리가 출력되지 않는다.

```powershell
.\build\Release\realtime_rnnoise_wasapi_480.exe --probe
```

현재 장치에서 확인한 결과:

```text
[Probe] Host API: Windows WASAPI
[Probe] Input device: 마이크(Realtek(R) Audio)
[Probe] Output device: 헤드폰(Realtek(R) Audio)
[Probe] Supported format: 48000 Hz, 16-bit PCM, input=2ch, output=2ch
[Probe] No audio stream was started.
```

형식 검사가 통과하면 실시간 모드를 실행한다.

```powershell
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode raw --seconds 10
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode framed --seconds 10
.\build\Release\realtime_rnnoise_wasapi_480.exe --mode rnnoise --seconds 10
```

480프레임 버전은 PortAudio 콜백과 RNNoise 프레임을 동일하게 맞춘 통합 기준선이다.
`framed`와 `rnnoise` 모드는 첫 입력 프레임을 모으기 위해 출력 FIFO에 480샘플의
초기 무음을 둔다.

### 4.1 480프레임 실시간 실행 결과

- 기록일: 2026-08-13
- 장치: Realtek 마이크 및 헤드폰
- 장치 형식: 48kHz, 16-bit PCM, 입력 2채널, 출력 2채널
- 콜백 크기: 480샘플, 10ms
- 실행 시간: 모드별 10초

세 모드가 모두 스트림 생성, 시작, 10초 처리 및 정상 종료까지 완료되었다.

| 항목 | `raw` | `framed` | `rnnoise` |
|---|---:|---:|---:|
| 콜백 수 | 999 | 999 | 999 |
| 처리한 오디오 샘플 | 479,520 | 479,520 | 479,520 |
| 처리한 480샘플 프레임 | 0 | 999 | 999 |
| 입력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| 출력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| FIFO overflow/underflow | 0/0 | 0/0 | 0/0 |
| PortAudio CPU load | 5.8327% | 7.29585% | 9.65951% |
| 평균 프레임 처리 시간 | 해당 없음 | 0.236us | 345.932us |
| P50 | 해당 없음 | 0.200us | 330.200us |
| P95 | 해당 없음 | 0.500us | 398.100us |
| P99 | 해당 없음 | 0.900us | 536.500us |
| 최대 처리 시간 | 해당 없음 | 19.200us | 1,209.500us |
| 평균 VAD 확률 | 해당 없음 | 해당 없음 | 0.102 |

#### 스트림 안정성

PortAudio 입력·출력 오류와 내부 FIFO 오류가 모든 모드에서 0회였다. 따라서 이번
10초 실행에서는 callback deadline을 놓치거나 내부 프레임 생산·소비 균형이 깨진
사례가 발견되지 않았다.

10ms 콜백을 10초 실행하면 이론적으로 약 1,000회의 콜백이 발생한다. 실제 999회와
479,520샘플은 약 9.99초 분량이며, 스트림 시작·종료 경계에 따른 정상 범위로 볼 수
있다. `raw`는 480샘플 프레임을 만들지 않으므로 `processedFrames=0`이 정상이다.

#### 장치 보고 지연

세 모드에서 PortAudio가 보고한 지연은 동일했다.

```text
입력 지연:  21.3333ms
출력 지연:  31.3333ms
단순 합계:  52.6666ms
```

동일한 값이 나온 것은 이 수치가 RNNoise 계산 시간이 아니라 현재 Realtek 장치와
WASAPI 드라이버 버퍼에 의해 주로 결정된다는 뜻이다. 현재 장치 보고값만 단순
합산해도 10ms 목표를 크게 넘으므로, 현 단계의 주 병목은 RNNoise 추론이 아니라
장치 입출력 경로다.

`framed`와 `rnnoise`에는 PortAudio가 보고하지 않는 480샘플 초기 출력 FIFO가
있어 애플리케이션에서 명시적으로 약 10ms가 더해진다. 따라서 단순 지연 예산은
약 62.67ms 이상이 될 가능성이 있지만, 이는 계산상 추정치이며 실제 음향 왕복
지연은 line-out/line-in 또는 상관 기반 측정으로 별도 확인해야 한다.

#### Framed 처리 비용

`framed` 모드는 480샘플을 조립해 그대로 복사한다. 평균 0.236us, P99 0.9us로
프레임 복사 자체의 계산 비용은 사실상 무시할 수 있는 수준이다. 다만 계산 시간이
짧더라도 첫 프레임이 완성될 때까지 기다리는 10ms의 프레임 지연은 존재한다.

#### RNNoise 처리 비용

RNNoise의 480샘플 처리 결과는 다음과 같다.

```text
평균: 0.345932ms
P50:  0.330200ms
P95:  0.398100ms
P99:  0.536500ms
최대: 1.209500ms
```

최대 처리 시간 1.2095ms는 10ms 콜백 예산의 약 12.1%이며, P99는 약 5.4%다.
따라서 이번 실행에서는 RNNoise 연산이 480샘플 콜백 deadline을 만족할 충분한
시간 여유를 보였다.

PortAudio CPU load는 `raw` 5.83%, `framed` 7.30%, `rnnoise` 9.66%로 증가했다.
RNNoise 적용에 따른 부하는 확인되지만, 현재 480프레임 실행의 안정성을 위협할
수준은 아니다. 프레임 처리 시간 통계는 480샘플 프레임 복사 또는 RNNoise 추론
구간을 측정하며, PCM16 채널 변환과 PortAudio callback 전체 비용은 CPU load에
더 잘 반영된다.

#### VAD 결과

평균 VAD 확률 `0.102`는 실행 구간 대부분을 RNNoise가 비음성 또는 무음에 가깝게
판단했다는 뜻이다. 테스트 중 발화량과 주변 소음에 따라 크게 달라지는 값이며,
그 자체로 음질이나 잡음 제거 성능을 나타내지는 않는다.

#### 콘솔 문자 깨짐

장치 이름이 `마이크`, `헤드폰` 대신 깨진 문자로 표시된 것은 PortAudio가 반환한
장치 이름과 Windows 콘솔의 문자 인코딩이 일치하지 않아 발생한 표시 문제다.
실제 장치 형식 선택과 오디오 처리 결과에는 영향을 주지 않았다. 명령 시작 부분의
이전 `Error` 문자열과 붙은 텍스트도 이번 세 스트림이 모두 정상 실행된 사실과
통계 결과를 보면 현재 실행 실패를 의미하지 않는다.

#### 현재 판단

- 48kHz/16-bit PCM, 2채널 독점 스트림 생성 성공
- raw, framed, rnnoise 모드 모두 10초 실행 성공
- PortAudio 및 FIFO 오류 0회
- RNNoise 최대 처리 시간 1.2095ms로 10ms callback deadline 충족
- 현재 가장 큰 지연 요인은 약 52.67ms로 보고된 장치 입출력 버퍼
- 다음 단계는 동일한 세 모드를 128샘플 콜백으로 실행하여 장치 보고 지연과
  실시간 안정성이 개선되는지 비교하는 것

## 5. 128프레임 저지연 WASAPI 실험

```powershell
.\build\Release\realtime_rnnoise_wasapi_128.exe --mode raw --seconds 10
.\build\Release\realtime_rnnoise_wasapi_128.exe --mode framed --seconds 10
.\build\Release\realtime_rnnoise_wasapi_128.exe --mode rnnoise --seconds 10
```

128프레임은 48kHz에서 약 2.67ms이다. 내부 고정 FIFO가 128샘플 콜백과
480샘플 RNNoise 프레임의 서로 다른 경계를 연결한다.

### 5.1 128프레임 실시간 실행 결과

- 기록일: 2026-08-13
- 장치: Realtek 마이크 및 헤드폰
- 장치 형식: 48kHz, 16-bit PCM, 입력 2채널, 출력 2채널
- 콜백 크기: 128샘플, 약 2.6667ms
- RNNoise 프레임: 480샘플, 10ms
- 실행 시간: 모드별 10초

`--probe`에서 48kHz/16-bit PCM, 입력 2채널, 출력 2채널 독점 형식 지원을 다시
확인했다. 이후 raw, framed, rnnoise 세 모드가 모두 정상적으로 실행되었다.

| 항목 | `raw` | `framed` | `rnnoise` |
|---|---:|---:|---:|
| 콜백 수 | 3,746 | 3,746 | 3,746 |
| 처리한 오디오 샘플 | 479,488 | 479,488 | 479,488 |
| 처리한 480샘플 프레임 | 0 | 998 | 998 |
| 입력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| 출력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| FIFO overflow/underflow | 0/0 | 0/0 | 0/0 |
| PortAudio CPU load | 5.27223% | 4.94772% | 7.81639% |
| 평균 프레임 처리 시간 | 해당 없음 | 0.181us | 337.958us |
| P50 | 해당 없음 | 0.100us | 328.300us |
| P95 | 해당 없음 | 0.500us | 368.500us |
| P99 | 해당 없음 | 0.700us | 463.200us |
| 최대 처리 시간 | 해당 없음 | 1.400us | 743.700us |
| 평균 VAD 확률 | 해당 없음 | 해당 없음 | 0.192 |

#### 스트림 안정성

세 모드 모두 PortAudio 입력·출력 overflow/underflow와 내부 FIFO 오류가 0회였다.
128샘플 callback에서도 10초 동안 sample 손실, 출력 고갈 또는 FIFO 적체가 발견되지
않았다.

10초 동안 이론적으로 약 3,750회의 callback이 예상되며 실제로는 3,746회와
479,488샘플을 처리했다. 이는 약 9.99초에 해당한다. framed와 rnnoise에서 완성된
프레임이 998개인 것도 정상이다.

```text
479,488 / 480 = 998개 완성 프레임 + 448개 잔여 샘플
```

#### 장치 보고 지연

128샘플 세 모드에서 동일하게 다음 지연이 보고되었다.

```text
입력 지연:  21.3333ms
출력 지연:  24.0000ms
단순 합계:  45.3333ms
```

480샘플 결과와 비교하면 다음과 같다.

| 콜백 크기 | 입력 지연 | 출력 지연 | 단순 합계 |
|---:|---:|---:|---:|
| 480샘플, 10ms | 21.3333ms | 31.3333ms | 52.6666ms |
| 128샘플, 2.6667ms | 21.3333ms | 24.0000ms | 45.3333ms |
| 변화 | 0ms | -7.3333ms | -7.3333ms |

콜백 크기를 480에서 128로 줄이자 출력 지연이 약 7.33ms 감소했다. 이는 콜백
주기의 차이인 `10 - 2.6667 = 7.3333ms`와 거의 일치한다. 장치 보고 지연 합계는
약 13.9% 감소했다.

반면 입력 지연 21.3333ms는 바뀌지 않았다. 현재 남아 있는 가장 큰 병목은
Realtek 입력 endpoint 또는 입력 드라이버 버퍼로 판단된다. callback 크기만 더
줄여도 이 입력 지연은 감소하지 않을 가능성이 있다.

framed와 rnnoise에는 별도로 480샘플 출력 FIFO가 있으므로 약 10ms의 명시적
애플리케이션 지연이 추가된다. 단순 예산상 다음과 같이 추정할 수 있다.

```text
raw 장치 보고 지연:               약 45.33ms
framed/RNNoise 고정 FIFO:         약 10.00ms
framed/RNNoise 단순 지연 추정:    약 55.33ms 이상
```

이 값은 PortAudio 보고값을 이용한 계산이며 실제 음향 왕복 측정값은 아니다.

#### RNNoise callback deadline 검증

128샘플 callback의 시간 예산은 약 2.6667ms다. RNNoise 결과를 이 예산과 비교하면
다음과 같다.

| 지표 | 처리 시간 | 2.6667ms 예산 사용률 |
|---|---:|---:|
| 평균 | 0.337958ms | 약 12.7% |
| P50 | 0.328300ms | 약 12.3% |
| P95 | 0.368500ms | 약 13.8% |
| P99 | 0.463200ms | 약 17.4% |
| 최대 | 0.743700ms | 약 27.9% |

P99와 최대 처리 시간이 모두 2.6667ms보다 충분히 짧고 PortAudio 오류도 발생하지
않았다. 따라서 현재 PC에서는 RNNoise를 callback 안에서 직접 실행하는 구조가
128샘플 조건에서도 10초 동안 안정적으로 동작했다.

480샘플 실행의 최대값 1.2095ms보다 이번 최대값 0.7437ms가 작지만, 이는 모델이
빨라진 것이 아니라 운영체제 스케줄링과 순간 부하의 차이로 볼 수 있다. 성능 판단은
여러 번 반복한 P99와 장시간 최대값을 기준으로 해야 한다.

#### CPU load 비교

| 모드 | 480샘플 | 128샘플 | 변화 |
|---|---:|---:|---:|
| raw | 5.8327% | 5.27223% | -0.56047%p |
| framed | 7.29585% | 4.94772% | -2.34813%p |
| rnnoise | 9.65951% | 7.81639% | -1.84312%p |

이번 실행에서는 callback 호출 횟수가 늘었음에도 128샘플 CPU load가 더 낮았다.
측정 시점의 시스템 부하 차이가 포함될 수 있으므로 작은 callback이 본질적으로 더
효율적이라는 의미는 아니다. 여러 회 반복 측정과 평균·분산 기록이 필요하다.

#### VAD 결과

평균 VAD 확률은 `0.192`였다. 480샘플 실행의 `0.102`보다 높지만 테스트 중 발화량과
주변 소음이 동일하게 통제되지 않았으므로 직접적인 모델 성능 차이로 해석할 수 없다.

#### 10초 실행 시 판단과 다음 단계

- 128샘플 raw, framed, rnnoise 모드 모두 10초 실행 성공
- PortAudio와 내부 FIFO 오류 모두 0회
- RNNoise P99 0.4632ms, 최대 0.7437ms로 2.6667ms deadline 충족
- 480샘플 대비 장치 보고 출력 지연 7.3333ms 감소
- 장치 보고 입력 지연 21.3333ms는 변화 없음
- 전체 지연 목표의 현재 주 병목은 RNNoise가 아니라 입력 장치·드라이버 버퍼
- 다음 단계는 RNNoise 128샘플 모드를 120초 이상 반복 실행한 뒤 실제 물리적
  왕복 지연을 측정하는 것

### 5.2 128프레임 120초 안정성 실행 결과

- 기록일: 2026-08-14
- 장치: Realtek 마이크 및 헤드폰
- 장치 형식: 48kHz, 16-bit PCM, 입력 2채널, 출력 2채널
- 콜백 크기: 128샘플, 약 2.6667ms
- 실행 시간: 모드별 120초
- 로그 위치: `log/`

raw, framed, rnnoise 세 모드를 각각 120초 실행했다. 세 로그 모두 정상적으로
통계까지 출력되었으며 PortAudio와 내부 FIFO 오류는 발견되지 않았다.

| 항목 | `raw` | `framed` | `rnnoise` |
|---|---:|---:|---:|
| 콜백 수 | 44,996 | 44,996 | 44,996 |
| 처리한 오디오 샘플 | 5,759,488 | 5,759,488 | 5,759,488 |
| 처리한 480샘플 프레임 | 0 | 11,998 | 11,998 |
| 입력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| 출력 overflow/underflow | 0/0 | 0/0 | 0/0 |
| FIFO overflow/underflow | 0/0 | 0/0 | 0/0 |
| PortAudio CPU load | 6.31690% | 4.82904% | 7.42001% |
| 평균 프레임 처리 시간 | 해당 없음 | 0.272us | 333.984us |
| P50 | 해당 없음 | 0.200us | 323.900us |
| P95 | 해당 없음 | 0.800us | 364.500us |
| P99 | 해당 없음 | 1.000us | 444.900us |
| 최대 처리 시간 | 해당 없음 | 9.900us | 1,270.600us |
| 평균 VAD 확률 | 해당 없음 | 해당 없음 | 0.245 |

#### 실행 시간과 처리량 검증

128샘플 callback은 48kHz에서 초당 375회 호출되므로 120초 동안 이론적으로
45,000회가 예상된다.

```text
48,000 / 128 = 초당 375 callback
375 * 120 = 45,000 callback
```

실제 처리량은 44,996회와 5,759,488샘플이었다.

```text
5,759,488 / 48,000 = 약 119.989초
```

예상값과 callback 네 번만 차이 나며, 스트림 시작·정지 경계를 고려하면 정상적인
120초 실행으로 판단한다. framed와 rnnoise의 11,998개 프레임도 처리 샘플 수와
정확히 일치한다.

```text
5,759,488 / 480 = 11,998개 완성 프레임 + 448개 잔여 샘플
```

#### 120초 스트림 안정성

모든 모드에서 다음 오류가 0회였다.

```text
PortAudio input overflow/underflow:  0/0
PortAudio output overflow/underflow: 0/0
Internal FIFO overflow/underflow:    0/0
```

따라서 로그 기준으로는 120초 동안 callback deadline 누락, 장치 입출력 데이터
손실, 출력 고갈 또는 FIFO 적체가 발생하지 않았다. 실제 청감상의 클릭·팝·순간
무음 여부는 로그만으로 알 수 없으므로 실행 중 청취 결과를 별도로 기록해야 한다.

#### 장치 보고 지연

세 모드에서 장치 보고 지연은 10초 실행과 동일했다.

```text
입력 지연: 21.3333ms
출력 지연: 24.0000ms
단순 합계: 45.3333ms
```

실행 시간이 120초로 늘어나도 보고 지연값이 증가하지 않았다. 장시간 실행으로
인해 버퍼가 점차 쌓이는 현상은 이번 통계에서 나타나지 않았다. 다만 실제 clock
drift는 더 긴 연속 실행과 물리적 입출력 신호 비교로 확인해야 한다.

#### Framed 처리 결과

```text
평균: 0.272us
P99:  1.000us
최대: 9.900us
```

480샘플 프레임 조립 후 복사하는 계산 비용은 2.6667ms callback 예산에 비해
무시할 수 있는 수준이다. FIFO 오류도 없으므로 128샘플 callback과 480샘플 처리
프레임의 경계가 120초 동안 안정적으로 유지됐다.

#### RNNoise 처리 결과와 callback 예산

RNNoise의 처리 시간은 다음과 같다.

| 지표 | 처리 시간 | 2.6667ms callback 예산 사용률 |
|---|---:|---:|
| 평균 | 0.333984ms | 약 12.5% |
| P50 | 0.323900ms | 약 12.1% |
| P95 | 0.364500ms | 약 13.7% |
| P99 | 0.444900ms | 약 16.7% |
| 최대 | 1.270600ms | 약 47.6% |

가장 오래 걸린 프레임도 callback 시간의 절반 이하에서 완료됐다.

```text
callback 예산: 2.6667ms
최대 처리 시간: 1.2706ms
남은 시간: 약 1.3961ms
```

P99와 최대값이 모두 deadline을 만족했고 실제 PortAudio 오류도 0회였으므로,
현재 PC에서 callback 내부 직접 RNNoise 추론은 120초 동안 안정적으로 동작했다.

#### 10초와 120초 RNNoise 결과 비교

| RNNoise 지표 | 10초 실행 | 120초 실행 |
|---|---:|---:|
| 평균 | 337.958us | 333.984us |
| P95 | 368.500us | 364.500us |
| P99 | 463.200us | 444.900us |
| 최대 | 743.700us | 1,270.600us |
| CPU load | 7.81639% | 7.42001% |

평균, P95, P99와 CPU load는 비슷한 수준을 유지했다. 장시간 실행으로 지속적인
성능 저하가 발생한 흔적은 없다. 최대값은 0.7437ms에서 1.2706ms로 증가했는데,
실행 시간이 길어지면서 드문 운영체제 스케줄링 지연이 관측된 것으로 볼 수 있다.
최대값은 여전히 callback deadline의 약 47.6%로 안전 범위 안에 있다.

#### CPU load와 VAD

RNNoise와 framed 모드의 CPU load 차이는 약 2.59%p였다.

```text
RNNoise: 7.42001%
Framed:  4.82904%
차이:    약 2.59097%p
```

Raw CPU load가 framed보다 높게 나온 것은 실행 시점의 시스템 부하 및 PortAudio
측정 변동이 포함된 결과일 수 있다. 한 번의 결과만으로 모드 간 계산 효율을
단정하지 않는다.

평균 VAD 확률은 `0.245`였다. 테스트 중 발화량과 주변 소음에 영향을 받으므로
잡음 제거 품질을 나타내는 지표로 직접 해석하지 않는다.

#### 120초 테스트 결론

- raw, framed, rnnoise 모드 모두 약 120초 실행 완료
- PortAudio 입력·출력 오류 0회
- 내부 FIFO overflow/underflow 0회
- RNNoise P99 0.4449ms로 2.6667ms deadline 충족
- RNNoise 최대 1.2706ms로 callback 예산의 약 47.6%
- 장시간 실행에 따른 평균 및 P99 성능 저하 없음
- 로그 기준 2분 안정성 테스트 통과
- 다음 단계는 동일 테스트 반복, 10분 이상의 단일 연속 스트림, 실제 물리적
  엔드투엔드 지연 및 청감 품질 측정

## 6. 결과 기록

각 실행에서 다음 값을 기록한다.

| 항목 | 의미 |
|---|---|
| Reported input/output latency | PortAudio가 보고한 장치 경로 지연 |
| Frame processing P50/P95/P99/max | 480샘플 처리 블록의 실행시간 |
| PortAudio overflow/underflow | 오디오 콜백 마감 실패 여부 |
| Internal FIFO overflow/underflow | 프레임 어댑터 안정성 |
| Stream CPU load | PortAudio가 계산한 스트림 CPU 부하 |
| Average VAD probability | RNNoise가 추정한 평균 음성 존재 확률 |

권장 완료 조건은 다음과 같다.

- 10분 연속 실행
- PortAudio overflow/underflow 0회
- 내부 FIFO overflow/underflow 0회
- RNNoise P99 처리시간이 2.67ms보다 충분히 작음
- `raw`, `framed`, `rnnoise` 모드의 실제 음향 왕복 지연 별도 기록

## 주의 사항

- RNNoise 자체가 480샘플 프레임과 내부 분석/합성 상태를 사용하므로 최종 10ms
  엔드투엔드 모델로 간주하면 안 된다.
- RNNoise는 순간 임펄스를 잡음으로 제거할 수 있으므로 AI 경로의 전체 지연 측정에는
  임펄스 대신 짧은 음성형 probe 또는 line-out/line-in 루프백을 사용하는 편이 좋다.
- 독점 모드는 48kHz/16-bit PCM을 고정하고 2채널 입출력을 먼저 검사한다. 마이크가
  모노인 경우 1채널 입력 조합까지 자동 검사하지만, 장치가 48kHz PCM16 자체를
  지원하지 않으면 스트림을 열지 않는다.
- 콜백 안에서는 콘솔 출력, 파일 I/O, 동적 메모리 할당, mutex 대기를 수행하지 않는다.
