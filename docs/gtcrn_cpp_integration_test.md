# GTCRN C++ 통합 테스트 기록

## 1. 문서 목적

이 문서는 Python 환경에서 검증한 GTCRN ONNX 모델을 C++ 오디오 파이프라인에 통합하는 과정과 단계별 테스트 결과를 기록한다.

현재 완료된 첫 번째 단계는 C++ ONNX Runtime에서 GTCRN 스펙트럼 프레임을 추론하고, 그 결과가 Python ONNX Runtime 결과와 동일한지 확인하는 오프라인 동등성 테스트다.

향후 다음 결과도 이 문서에 계속 추가한다.

1. C++ Streaming STFT/ISTFT 동등성 테스트
2. 48 kHz 장치 형식과 16 kHz GTCRN 사이의 리샘플링 테스트
3. FIFO 기반 C++ 오디오 파이프라인 시뮬레이션
4. WASAPI 실제 입출력 통합 테스트
5. 장시간 안정성 및 실제 물리적 왕복 지연 측정

---

## 2. C++ ONNX 오프라인 프레임 동등성 테스트

### 2.1 테스트 일자

- 2026-08-23

### 2.2 테스트 목적

이 테스트는 오디오 입출력이나 STFT/ISTFT를 포함하지 않고 GTCRN ONNX 모델 추론 부분만 분리하여 다음 사항을 확인한다.

- C++ ONNX Runtime에서 모델이 정상적으로 로드되는지 확인
- 모델의 입력 및 출력 이름, shape, 데이터 타입 확인
- 스펙트럼 프레임 단위 추론 확인
- `conv_cache`, `tra_cache`, `inter_cache` 상태 전달 확인
- 새 음성 구간을 시작할 때 캐시가 정상적으로 초기화되는지 확인
- Python과 C++의 모든 출력값이 동일한지 확인
- 프레임 추론 시간이 16 ms hop budget 이내인지 확인
- 출력 및 캐시에 NaN 또는 Inf가 발생하지 않는지 확인

### 2.3 관련 파일

- C++ ONNX 래퍼: `src/audio/gtcrn_onnx_enhancer.h`
- C++ ONNX 구현: `src/audio/gtcrn_onnx_enhancer.cpp`
- 오프라인 테스트: `src/gtcrn_onnx_offline_test.cpp`
- ONNX 모델: `third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx`
- Python 입력 기준 데이터: `build/gtcrn_cpp_python_input.bin`
- Python 출력 기준 데이터: `build/gtcrn_cpp_python_reference.bin`
- C++ 출력 데이터: `build/gtcrn_cpp_result.bin`

`build` 폴더의 바이너리 기준 데이터는 테스트 도중 생성되는 파일이므로 Git 저장 대상에는 포함하지 않는다.

### 2.4 테스트 조건

| 항목 | 설정 |
|---|---:|
| ONNX Runtime | 1.15.1, CPU Execution Provider |
| CPU intra-op threads | 1 |
| 입력 프레임 shape | `(1, 257, 1, 2)` |
| 출력 프레임 shape | `(1, 257, 1, 2)` |
| 프레임당 주파수 bin | 257 |
| 복소수 표현 | 마지막 차원의 `[real, imaginary]` |
| 한 번의 입력 프레임 수 | 611 |
| 반복 횟수 | 10 |
| 총 측정 프레임 수 | 6,110 |
| 워밍업 프레임 | 100 |
| GTCRN hop budget | 16 ms |
| Python/C++ 최대 허용 오차 | `1e-5` |

입력 데이터는 `baseline_mix.wav`를 Python 기준 코드와 동일한 설정으로 STFT하여 만든 611개 스펙트럼 프레임이다. Python과 C++에 같은 raw float32 입력을 전달하여 STFT 구현 차이가 모델 동등성 비교에 영향을 주지 않도록 했다.

### 2.5 실행 명령

```powershell
.\build\Release\gtcrn_onnx_offline_test.exe `
  --input .\build\gtcrn_cpp_python_input.bin `
  --reference .\build\gtcrn_cpp_python_reference.bin `
  --dump .\build\gtcrn_cpp_result.bin `
  --warmup-frames 100 `
  --repetitions 10 `
  --threads 1 `
  --tolerance 1e-5
```

### 2.6 실행 결과 원문

```text
[GTCRN C++ ONNX offline frame test]
Model: "C:\voice_project\third_party\gtcrn\stream\onnx_models\gtcrn_simple.onnx"
CPU threads: 1
Frames per pass: 611
Measured frames: 6110
Input/output shape: (1, 257, 1, 2)
Model frame mean/P50/P95/P99/max: 1.0153/0.9963/1.1173/1.2831/1.8558 ms
Hop budget: 16.0000 ms
RTF: 0.0635
Deadline misses: 0/6110
Output/cache finite: yes
Python/C++ max/mean/RMS error: 0.00000000e+00/0.00000000e+00/0.00000000e+00
Allowed max error: 9.99999975e-06
C++ result dump: "C:\voice_project\build\gtcrn_cpp_result.bin"
GTCRN C++ ONNX offline frame test passed.
```

### 2.7 성능 결과 요약

| 측정 항목 | 결과 |
|---|---:|
| 평균 추론 시간 | 1.0153 ms |
| P50 | 0.9963 ms |
| P95 | 1.1173 ms |
| P99 | 1.2831 ms |
| 최대 추론 시간 | 1.8558 ms |
| Hop budget | 16.0000 ms |
| RTF | 0.0635 |
| Deadline miss | 0 / 6,110 |
| 출력 및 캐시 유한값 검사 | 통과 |
| 최종 판정 | PASS |

평균 추론 시간 기준으로 16 ms 예산 중 약 1.0153 ms를 사용했다. 평균적인 추론 시간 여유는 약 14.9847 ms다. P99 기준 여유는 약 14.7169 ms이며, 가장 느린 프레임도 약 14.1442 ms의 여유를 남겼다.

RTF 0.0635는 한 프레임의 16 ms 오디오 시간 중 모델 추론이 평균적으로 약 6.35%를 사용한다는 뜻이다. 모델 추론 연산만 놓고 보면 CPU 단일 스레드에서도 현재 16 ms 프레임 주기를 충분히 만족한다.

### 2.8 Python/C++ 동등성 결과

| 오차 항목 | 결과 |
|---|---:|
| 최대 절대 오차 | `0.00000000e+00` |
| 평균 절대 오차 | `0.00000000e+00` |
| RMS 오차 | `0.00000000e+00` |
| 허용 최대 오차 | 약 `1e-5` |
| 동등성 판정 | PASS |

비교 대상에는 611개 프레임의 GTCRN 출력 스펙트럼뿐만 아니라 마지막 프레임 처리 후의 다음 상태도 포함된다.

- `conv_cache`
- `tra_cache`
- `inter_cache`

모든 비교 오차가 0이므로 다음 사항을 확인할 수 있다.

1. C++과 Python이 동일한 ONNX 모델 입력 배열 순서를 사용한다.
2. 실수부와 허수부의 배치가 동일하다.
3. 프레임 사이의 상태 캐시 전달 순서가 동일하다.
4. C++의 캐시 초기화와 갱신이 Python 구현과 동일하다.
5. ONNX Runtime C++ 통합 과정에서 수치 결과가 변하지 않았다.

출력의 `Allowed max error`가 `9.99999975e-06`으로 표시되는 것은 `1e-5`를 float32로 저장하고 출력할 때 발생하는 표현 차이다. 허용 오차 설정 자체가 잘못된 것은 아니다.

### 2.9 현재 단계에서 확인된 결론

GTCRN ONNX 모델의 C++ 추론 통합은 정상적으로 동작한다. Python ONNX 결과와 C++ ONNX 결과가 완전히 일치했으며, 6,110개 측정 프레임에서 deadline miss가 발생하지 않았다.

따라서 다음 단계에서는 `GtcrnOnnxEnhancer`를 모델 추론 계층으로 그대로 사용하고, 그 앞뒤에 C++ Streaming STFT/ISTFT를 연결할 수 있다.

### 2.10 현재 테스트에 포함되지 않은 항목

이번 결과는 전체 오디오 파이프라인의 엔드투엔드 지연시간을 의미하지 않는다. 다음 항목은 아직 측정에 포함되지 않았다.

- WAV 디코딩 시간
- C++ Streaming STFT
- C++ Streaming ISTFT 및 overlap-add
- 48 kHz에서 16 kHz로의 다운샘플링
- 16 kHz에서 48 kHz로의 업샘플링
- mono/stereo 채널 변환
- 입력 및 출력 FIFO 대기 시간
- worker thread 스케줄링 지연
- WASAPI 입력 및 출력 버퍼 지연
- 오디오 장치의 물리적 왕복 지연

또한 현재 GTCRN 설정은 16 kHz에서 `hop_length=256`이므로 프레임 주기가 16 ms다. 추론 시간이 약 1 ms라고 하더라도 현재 프레임 구조 자체로는 10 ms 이하 엔드투엔드 목표를 충족한다고 판단할 수 없다.

---

## 3. 다음 C++ 통합 테스트 계획

### 3.1 C++ Streaming STFT/ISTFT 동등성 테스트

다음 구현 대상은 `src/audio/streaming_stft.h`와 `src/audio/streaming_stft.cpp`다.

검증 항목은 다음과 같다.

- 256-sample 입력 블록 누적
- 512-point FFT 및 IFFT
- periodic square-root Hann window
- 시작 시 한 hop 길이의 zero padding
- 실수부와 허수부 스펙트럼 배열 생성
- ISTFT overlap-add 및 window power 정규화
- Python Streaming STFT 입력과 C++ 입력의 원소 단위 비교
- Python enhanced waveform과 C++ enhanced waveform 비교

이 단계가 통과하면 다음 경로가 C++에서 완성된다.

```text
16 kHz mono waveform
    → C++ Streaming STFT
    → C++ GTCRN ONNX
    → C++ Streaming ISTFT
    → 16 kHz mono enhanced waveform
```

### 3.2 이후 단계

Streaming STFT/ISTFT 검증 후 다음 순서로 진행한다.

1. 48 kHz ↔ 16 kHz 리샘플링 구현 및 품질·지연 측정
2. 128-sample WASAPI callback을 모사한 FIFO 파이프라인 테스트
3. worker thread 기반 GTCRN 처리 구조 구현
4. 실제 WASAPI 입출력 연결
5. 30초, 120초, 10분, 10분 연속 5회 안정성 테스트
6. 물리적 왕복 지연 측정

---

## 4. C++ 통합 테스트 이력

| 날짜 | 테스트 | 결과 | 핵심 지표 |
|---|---|---|---|
| 2026-08-23 | GTCRN C++ ONNX 오프라인 프레임 동등성 | PASS | Python/C++ 최대 오차 0, P99 1.2831 ms, deadline miss 0/6,110 |
