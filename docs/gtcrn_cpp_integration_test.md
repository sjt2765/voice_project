# GTCRN C++ 통합 테스트 기록

## 1. 문서 목적

이 문서는 Python 환경에서 검증한 GTCRN ONNX 모델을 C++ 오디오 파이프라인에 통합하는 과정과 단계별 테스트 결과를 기록한다.

현재 다음 다섯 단계를 완료했다.

1. C++ ONNX Runtime에서 GTCRN 스펙트럼 프레임 추론 및 Python 결과와의 동등성 검증
2. C++ Streaming STFT/ISTFT와 GTCRN ONNX를 연결한 16 kHz 전체 파형 경로 검증
3. 48 kHz 장치 형식과 16 kHz GTCRN 사이의 고정 3:1 Streaming 리샘플러 검증
4. 실제 음성 파일을 사용한 48 kHz FIFO 기반 C++ 전체 GTCRN 파이프라인 검증
5. Callback/worker 분리용 lock-free SPSC audio block queue 및 동시성 검증

향후 다음 결과도 이 문서에 계속 추가한다.

1. SPSC queue와 GTCRN worker를 연결한 비동기 processor 검증
2. 실제 시간 pacing 및 WASAPI 실제 입출력 통합 테스트
3. 단기·장시간 안정성 테스트
4. GTCRN hop 및 모델 지연 구조 최적화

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

## 3. C++ Streaming STFT/ISTFT 전체 파형 동등성 테스트

### 3.1 결과 기록 시각

- 2026-08-23 16:06:08 KST (UTC+09:00)

### 3.2 테스트 목적

이 테스트는 C++에서 구현한 causal Streaming STFT/ISTFT와 기존 `GtcrnOnnxEnhancer`를 연결하여 다음 사항을 확인한다.

- 256-sample 오디오 블록을 512-point STFT 프레임으로 변환하는 과정이 Python 기준 구현과 일치하는지 확인
- 입력 스펙트럼을 그대로 ISTFT에 전달했을 때 원본 파형이 복원되는지 확인
- `Streaming STFT → GTCRN ONNX → Streaming ISTFT` 전체 경로가 정상적으로 동작하는지 확인
- C++ enhanced waveform이 Python enhanced waveform과 일치하는지 확인
- 상태를 초기화한 뒤 같은 입력을 처리했을 때 동일한 결과가 재현되는지 확인
- 모든 출력과 모델 상태에 NaN 또는 Inf가 없는지 확인
- 전체 처리 시간이 16 ms hop budget을 만족하는지 확인

### 3.3 관련 파일

- Streaming STFT/ISTFT 인터페이스: `src/audio/streaming_stft.h`
- Streaming STFT/ISTFT 구현: `src/audio/streaming_stft.cpp`
- GTCRN ONNX 인터페이스: `src/audio/gtcrn_onnx_enhancer.h`
- GTCRN ONNX 구현: `src/audio/gtcrn_onnx_enhancer.cpp`
- C++ 통합 테스트: `src/gtcrn_streaming_stft_test.cpp`
- Python 기준 구현: `experiments/gtcrn/gtcrn_onnx_audio_streaming_test.py`
- Python 기준 데이터 및 C++ dump: `build/gtcrn_streaming_reference/`

`build` 폴더 아래의 바이너리 기준 데이터와 C++ dump는 테스트 중 생성되는 파일이므로 Git 저장 대상에는 포함하지 않는다.

### 3.4 테스트 조건

| 항목 | 설정 |
|---|---:|
| 입력 샘플 수 | 156,302 |
| 종료 zero padding | 114 samples |
| 한 번의 입력 프레임 수 | 611 |
| 반복 횟수 | 10 |
| 총 측정 프레임 수 | 6,110 |
| 워밍업 프레임 | 100 |
| CPU intra-op threads | 1 |
| 샘플레이트 | 16,000 Hz |
| FFT 및 window 길이 | 512 samples |
| Hop 길이 | 256 samples, 16 ms |
| Window | periodic square-root Hann |
| 스펙트럼 shape | `(1, 257, 1, 2)` |
| 스펙트럼 최대 허용 오차 | `1e-4` |
| 파형 최대 허용 오차 | `1e-4` |
| Reset 재현성 최대 허용 오차 | `1e-7` |

입력 끝에는 마지막 불완전 hop을 처리하기 위해 114개의 zero padding sample을 추가했다. 실제 입력과 padding을 합치면 156,416 samples이며, 이를 256 samples 단위로 나누면 총 611개 프레임이 된다.

### 3.5 실행 명령

```powershell
.\build\Release\gtcrn_streaming_stft_test.exe `
  --input .\build\gtcrn_streaming_reference\python_input_waveform.bin `
  --stft-reference .\build\gtcrn_streaming_reference\python_streaming_stft.bin `
  --identity-reference .\build\gtcrn_streaming_reference\python_identity_waveform.bin `
  --enhanced-reference .\build\gtcrn_streaming_reference\python_enhanced_waveform.bin `
  --dump-dir .\build\gtcrn_streaming_reference `
  --warmup-frames 100 `
  --repetitions 10 `
  --threads 1 `
  --spectral-tolerance 1e-4 `
  --waveform-tolerance 1e-4
```

### 3.6 실행 결과 원문

```text
[GTCRN C++ Streaming STFT/ISTFT test]
Input samples: 156302
End padding samples: 114
Frames per pass: 611
Measured frames: 6110
Format: 16000 Hz, FFT=512, hop=256, sqrt-Hann
Spectrum shape: (1, 257, 1, 2)
STFT mean/P50/P95/P99/max: 0.0053/0.0052/0.0056/0.0085/0.0264 ms
Identity ISTFT mean/P50/P95/P99/max: 0.0060/0.0058/0.0063/0.0102/0.0492 ms
ONNX mean/P50/P95/P99/max: 0.9865/0.9697/1.0550/1.1542/1.8102 ms
Enhanced ISTFT mean/P50/P95/P99/max: 0.0061/0.0060/0.0066/0.0101/0.0259 ms
Production pipeline mean/P50/P95/P99/max: 0.9980/0.9810/1.0671/1.1664/1.8269 ms
Hop budget: 16.0000 ms
Pipeline RTF: 0.0624
Deadline misses: 0/6110
All output/state finite: yes
Identity input/C++ max/mean/RMS: 5.96046448e-08/2.39975641e-09/4.87807080e-09
Reset reproducibility max error: 0.00000000e+00
Python/C++ STFT max/mean/RMS: 1.90734863e-06/7.33376254e-08/1.14964528e-07
Python/C++ identity max/mean/RMS: 8.94069672e-08/2.85290738e-09/5.51266951e-09
Python/C++ enhanced max/mean/RMS: 8.94069672e-08/5.17046659e-09/8.24986734e-09
Allowed spectral/waveform/reset max error: 9.99999975e-05/9.99999975e-05/1.00000001e-07
C++ dumps: "C:\voice_project\build\gtcrn_streaming_reference"
GTCRN C++ Streaming STFT/ISTFT test passed.
```

### 3.7 처리 시간 결과

| 처리 구간 | 평균 | P50 | P95 | P99 | 최대 |
|---|---:|---:|---:|---:|---:|
| Streaming STFT | 0.0053 ms | 0.0052 ms | 0.0056 ms | 0.0085 ms | 0.0264 ms |
| Identity ISTFT | 0.0060 ms | 0.0058 ms | 0.0063 ms | 0.0102 ms | 0.0492 ms |
| GTCRN ONNX | 0.9865 ms | 0.9697 ms | 1.0550 ms | 1.1542 ms | 1.8102 ms |
| Enhanced ISTFT | 0.0061 ms | 0.0060 ms | 0.0066 ms | 0.0101 ms | 0.0259 ms |
| Production pipeline | 0.9980 ms | 0.9810 ms | 1.0671 ms | 1.1664 ms | 1.8269 ms |

Production pipeline은 실제 강화 경로인 `Streaming STFT → GTCRN ONNX → Enhanced ISTFT`의 합계다. 동등성 검증용 Identity ISTFT 시간은 이 합계에 포함되지 않는다.

| 파이프라인 지표 | 결과 |
|---|---:|
| Hop budget | 16.0000 ms |
| 평균 예산 사용률 | 약 6.24% |
| 평균 처리 여유 | 약 15.0020 ms |
| P99 처리 여유 | 약 14.8336 ms |
| 최대 처리 시간 기준 여유 | 약 14.1731 ms |
| Pipeline RTF | 0.0624 |
| Deadline miss | 0 / 6,110 |

전체 파이프라인은 평균 0.9980 ms에 처리되었고, 가장 느린 프레임도 1.8269 ms로 16 ms budget 안에 들어왔다. 평균 처리 시간의 약 98.85%는 GTCRN ONNX 추론이 차지하며, STFT와 enhanced ISTFT의 평균 합계는 약 0.0114 ms다.

### 3.8 수치 동등성 및 안정성 결과

| 비교 항목 | 최대 오차 | 평균 오차 | RMS 오차 | 허용 최대 오차 | 판정 |
|---|---:|---:|---:|---:|---|
| 입력/Identity C++ 파형 | `5.96046448e-08` | `2.39975641e-09` | `4.87807080e-09` | `1e-4` | PASS |
| Python/C++ STFT | `1.90734863e-06` | `7.33376254e-08` | `1.14964528e-07` | `1e-4` | PASS |
| Python/C++ Identity 파형 | `8.94069672e-08` | `2.85290738e-09` | `5.51266951e-09` | `1e-4` | PASS |
| Python/C++ Enhanced 파형 | `8.94069672e-08` | `5.17046659e-09` | `8.24986734e-09` | `1e-4` | PASS |

Python/C++ STFT 최대 오차는 약 `1.91e-6`으로 허용 오차 `1e-4`보다 약 52배 작다. Identity 및 enhanced waveform 최대 오차도 약 `8.94e-8`에 불과하다. 따라서 C++의 window 적용, FFT/IFFT, 복소수 배열 순서, overlap-add 및 정규화가 Python 기준 구현과 수치적으로 일치한다고 판단할 수 있다.

Reset 재현성 최대 오차는 정확히 0이었다. 같은 객체를 reset한 후 같은 입력을 다시 처리했을 때 결과가 완전히 동일하므로 STFT/ISTFT와 GTCRN 캐시 상태가 정상적으로 초기화된다. 모든 출력과 상태도 유한값 검사를 통과했다.

### 3.9 현재 단계에서 확인된 결론

테스트의 최종 결과는 `PASS`다. 다음 16 kHz mono C++ 경로가 Python 기준 결과와 동등하게 동작함을 확인했다.

```text
16 kHz mono waveform
    → C++ Streaming STFT
    → C++ GTCRN ONNX
    → C++ Streaming ISTFT
    → 16 kHz mono enhanced waveform
```

6,110개 측정 프레임에서 deadline miss가 없었고 P99 전체 처리 시간은 1.1664 ms였다. 따라서 현재 PC의 CPU 단일 스레드 실행 조건에서는 16 ms마다 한 프레임을 처리할 계산 성능이 충분하다.

### 3.10 현재 테스트에 포함되지 않은 항목

이번 결과는 메모리에 저장된 파형을 실제 시간 간격 없이 순차 처리한 성능 및 동등성 테스트다. 다음 항목은 아직 포함되지 않았다.

- 48 kHz 장치 입력을 16 kHz로 변환하는 streaming downsampling
- 강화된 16 kHz 출력을 48 kHz로 변환하는 streaming upsampling
- 16-bit PCM과 float 사이의 변환 및 stereo/mono 채널 변환
- callback thread와 worker thread 사이의 FIFO 대기 시간
- 실제 시간에 맞춘 thread pacing 및 스케줄링 지연
- WASAPI 입출력 버퍼와 오디오 장치 지연
- 전체 시스템의 물리적 왕복 지연

또한 16 kHz에서 256-sample hop은 16 ms이고 512-sample window는 32 ms다. 처리 시간이 약 1 ms라는 사실만으로 10 ms 이하 엔드투엔드 지연 목표를 달성했다고 볼 수는 없다. 이 구조적 프레임 지연은 향후 모델 및 frontend 최적화 단계에서 별도로 다뤄야 한다.

---

## 4. 48 kHz ↔ 16 kHz Streaming 리샘플러 테스트

### 4.1 결과 기록 시각

- 2026-08-23 16:53:05 KST (UTC+09:00)

### 4.2 테스트 목적

이 테스트는 48 kHz 오디오 장치와 16 kHz GTCRN 사이에 구현한 고정 비율 Streaming 리샘플러가 다음 조건을 만족하는지 검증한다.

- 48 kHz mono float 입력을 16 kHz로 정확히 3:1 downsampling
- 16 kHz mono float 입력을 48 kHz로 정확히 1:3 upsampling
- 128-frame callback 경계에서도 샘플 누락과 중복 없이 phase 유지
- 한 번에 처리한 결과와 작은 block으로 나눈 결과의 일치
- 출력 버퍼가 부족한 backpressure 상황에서 안전하게 중단하고 재개
- `reset()` 이후 동일 결과 재현
- FIR filter의 실제 impulse peak와 설계 group delay 일치
- DC 및 음성 통과대역 gain 보존
- 16 kHz Nyquist를 넘는 입력의 alias 억제
- 48→16→48 kHz 왕복 파형 오차 확인
- callback budget 대비 처리시간과 deadline miss 측정
- 출력과 내부 상태의 NaN/Inf 검사

### 4.3 관련 파일

- Streaming resampler 인터페이스: `src/audio/streaming_resampler.h`
- Streaming resampler 구현: `src/audio/streaming_resampler.cpp`
- 단독 검증 프로그램: `src/gtcrn_streaming_resampler_test.cpp`
- 진단용 dump 디렉터리: `build/gtcrn_resampler_results/`

진단용 dump에는 다음 raw mono float32 파일이 생성된다.

- `resampler_input_48k.bin`
- `resampler_downsampled_16k.bin`
- `resampler_roundtrip_48k.bin`
- `resampler_down_impulse_16k.bin`
- `resampler_up_impulse_48k.bin`

`build` 폴더의 결과 파일은 테스트 과정에서 다시 만들 수 있으므로 Git 저장 대상에는 포함하지 않는다.

### 4.4 리샘플러 설계

| 항목 | 설정 |
|---|---:|
| 장치 샘플레이트 | 48,000 Hz |
| GTCRN 샘플레이트 | 16,000 Hz |
| 변환 비율 | 3:1 / 1:3 |
| FIR 길이 | 127 taps |
| FIR 형식 | Blackman-windowed sinc low-pass |
| Cutoff | 8,000 Hz |
| 48 kHz 기준 group delay | 63 samples |
| 16 kHz 기준 group delay | 21 samples |
| 방향별 필터 지연 | 1.3125 ms |
| Down/Up 합산 필터 지연 | 2.6250 ms |

Upsampling은 입력 사이에 실제 zero sample 두 개를 저장하지 않고 FIR을 세 phase로 나누어 필요한 출력만 계산하는 polyphase 구조를 사용한다. Downsampling과 upsampling 모두 block 사이에 FIR history를 보존하며, 실시간 `process()` 함수 안에서는 동적 메모리 할당을 하지 않는다.

### 4.5 테스트 조건

| 항목 | 설정 |
|---|---:|
| 합성 입력 길이 | 2초 |
| 한 번의 48 kHz 입력 sample 수 | 96,000 |
| Callback 크기 | 128 frames |
| Callback 시간 예산 | 2.666667 ms |
| 워밍업 block | 100 |
| 반복 횟수 | 10 |
| 총 측정 callback | 7,500 |
| 통과대역 검사 주파수 | 1 kHz, 6 kHz |
| 저지대역 검사 주파수 | 10 kHz |
| 통과대역 허용 gain 오차 | ±0.10 dB |
| 10 kHz 최대 허용 gain | -60 dB 이하 |
| Round-trip RMS 허용 오차 | `1e-3` 이하 |

입력은 440 Hz, 1 kHz, 3.5 kHz 및 6 kHz 성분을 합친 결정론적 합성 신호다. 이 테스트는 Python 또는 SciPy 결과와 직접 비교하는 방식이 아니라, 동일 C++ 입력의 block 불변성 및 독립적인 sample 수·impulse·DC·주파수 특성을 함께 검사한다.

### 4.6 실행 명령

```powershell
.\build\Release\gtcrn_streaming_resampler_test.exe `
  --seconds 2 `
  --callback-frames 128 `
  --warmup-blocks 100 `
  --repetitions 10 `
  --dump-dir .\build\gtcrn_resampler_results
```

### 4.7 실행 결과 원문

```text
[GTCRN C++ Streaming Resampler test]
Format: 48000 Hz -> 16000 Hz -> 48000 Hz, ratio=3:1
FIR: 127 taps, Blackman-windowed sinc, cutoff=8000 Hz
Filter delay: 63 device samples / 21 model samples (1.312500 ms each direction)
Input samples per pass: 96000
Callback frames: 128 (2.666667 ms)
Measured callbacks: 7500
128-frame downsample pattern: 43/43/42
Sample counts (input/downsampled/round-trip): 96000/32000/96000
One-shot/block max error (down/up): 0.00000000e+00/0.00000000e+00
Backpressure max error (down/up): 0.00000000e+00/0.00000000e+00
Reset max error (down/up): 0.00000000e+00/0.00000000e+00
DC max error (down/up): 0.00000000e+00/3.81469727e-06
Round-trip max/mean/RMS error: 2.73180604e-02/1.25550044e-05/1.45799738e-04
Impulse peak (down/up): 21/63 samples
Downsample gain (1k/6k/10k): 0.0000/-0.0007/-81.9413 dB
Downsample mean/P50/P95/P99/max: 0.0107/0.0107/0.0110/0.0122/0.0290 ms
Upsample mean/P50/P95/P99/max: 0.0084/0.0084/0.0086/0.0097/0.0292 ms
Combined resampling mean/P50/P95/P99/max: 0.0191/0.0191/0.0196/0.0211/0.0573 ms
Callback budget: 2.6667 ms
Resampling RTF: 0.0072
Deadline misses: 0/7500 (0.0000%)
All output/state finite: yes

[Checks]
Sample count: PASS
128-frame phase pattern: PASS
Block continuity: PASS
Output backpressure: PASS
Reset reproducibility: PASS
Impulse latency: PASS
DC gain: PASS
Passband/stopband: PASS
Round-trip waveform: PASS
Timing: PASS
Finite values: PASS
Diagnostic dumps: "C:\voice_project\build\gtcrn_resampler_results"
GTCRN C++ Streaming Resampler test passed.
```

### 4.8 샘플 수와 Streaming 상태 결과

| 측정 항목 | 결과 | 판정 |
|---|---:|---|
| 입력 sample 수 | 96,000 | PASS |
| Downsample 출력 | 32,000 | PASS |
| Round-trip 출력 | 96,000 | PASS |
| 128-frame 출력 패턴 | 43 / 43 / 42 | PASS |
| One-shot/block 최대 오차, down/up | 0 / 0 | PASS |
| Backpressure 최대 오차, down/up | 0 / 0 | PASS |
| Reset 최대 오차, down/up | 0 / 0 | PASS |

128개의 48 kHz sample은 평균 42.666개의 16 kHz sample에 해당한다. 따라서 callback별 출력 개수는 일정하지 않지만 `43 + 43 + 42 = 128`로 세 callback마다 정확히 정렬된다. One-shot과 block 처리 결과가 완전히 같으므로 callback 경계에서 FIR history 또는 decimation phase가 손실되지 않는다.

작은 출력 버퍼로 여러 번 중단한 backpressure 테스트도 오차 0으로 통과했다. 따라서 호출자는 `inputConsumed` 위치부터 남은 입력을 다시 전달하여 데이터를 손실 없이 처리할 수 있다.

### 4.9 필터 지연과 신호 품질 결과

| 측정 항목 | 결과 | 판정 |
|---|---:|---|
| Downsample impulse peak | 21 model samples | PASS |
| Upsample impulse peak | 63 device samples | PASS |
| Downsample DC 최대 오차 | 0 | PASS |
| Upsample DC 최대 오차 | `3.81469727e-06` | PASS |
| 1 kHz gain | 0.0000 dB | PASS |
| 6 kHz gain | -0.0007 dB | PASS |
| 10 kHz gain | -81.9413 dB | PASS |
| Round-trip 평균 절대 오차 | `1.25550044e-05` | PASS |
| Round-trip RMS 오차 | `1.45799738e-04` | PASS |
| Round-trip 최대 절대 오차 | `2.73180604e-02` | 참고 |

Impulse peak는 설계 group delay인 downsampling 21 model samples와 upsampling 63 device samples에 정확히 나타났다. 각 방향의 지연은 1.3125 ms이며, 두 방향만 합산한 리샘플러 왕복 필터 지연은 2.6250 ms다.

1 kHz와 6 kHz는 거의 감쇠 없이 통과했다. 10 kHz 성분은 약 -81.94 dB로 억제되어 허용 기준 -60 dB보다 약 21.94 dB 더 낮다. 따라서 이번 합성 주파수 검사에서는 10 kHz 성분이 16 kHz 신호의 가청 대역으로 강하게 aliasing되는 문제가 발견되지 않았다.

Round-trip 최대 오차는 약 0.0273이지만 평균 오차와 RMS 오차는 각각 약 `1.26e-5`, `1.46e-4`다. 최대값은 유한 길이 신호 시작 시 FIR history가 zero인 상태에서 발생하는 시작 transient의 영향을 포함한다. RMS 오차는 허용값 `1e-3`보다 약 6.86배 작아 테스트 판정은 PASS다.

### 4.10 처리시간 결과

| 처리 구간 | 평균 | P50 | P95 | P99 | 최대 |
|---|---:|---:|---:|---:|---:|
| 48→16 kHz downsampling | 0.0107 ms | 0.0107 ms | 0.0110 ms | 0.0122 ms | 0.0290 ms |
| 16→48 kHz upsampling | 0.0084 ms | 0.0084 ms | 0.0086 ms | 0.0097 ms | 0.0292 ms |
| Down/Up 합산 | 0.0191 ms | 0.0191 ms | 0.0196 ms | 0.0211 ms | 0.0573 ms |

| 전체 지표 | 결과 |
|---|---:|
| 128-frame callback budget | 2.6667 ms |
| 평균 RTF | 0.0072 |
| 평균 예산 사용률 | 약 0.72% |
| P99 처리 여유 | 약 2.6456 ms |
| 최대 처리시간 기준 여유 | 약 2.6094 ms |
| Deadline miss | 0 / 7,500 |

Down/Up 합산 평균 처리시간은 0.0191 ms로 2.6667 ms callback 예산의 약 0.72%다. 7,500개 측정 callback에서 deadline miss가 없었으며 P99와 최대 처리시간 모두 callback budget 안에 들어왔다.

### 4.11 최종 판정

모든 검사 항목이 `PASS`이며 출력과 내부 상태는 모두 유한값이었다. 따라서 고정 3:1 Streaming 리샘플러의 sample 수, block 연속성, 출력 backpressure, reset, FIR 지연, 기본 주파수 품질 및 처리 성능이 정상임을 확인했다.

이번 결과는 리샘플러 단독 테스트이며 다음 항목은 포함하지 않는다.

- Streaming resampler와 GTCRN STFT/ONNX/ISTFT를 연결한 통합 처리
- 48 kHz stereo PCM16과 mono float 사이의 형식 변환
- 입력 및 출력 FIFO의 실제 대기 sample 수
- callback thread와 worker thread의 동시 실행
- 실제 시간 pacing과 Windows thread scheduling
- WASAPI 및 물리적 오디오 장치 지연

---

## 5. 실제 음성 기반 FIFO 전체 Streaming 파이프라인 테스트

### 5.1 결과 기록 시각

- 2026-08-23 17:46:04 KST (UTC+09:00)

### 5.2 테스트 목적

이 테스트는 실제 음성을 48 kHz mono float32 raw 형식으로 변환한 파일을 입력으로 사용하여, 지금까지 개별 검증한 모든 C++ 구성요소를 하나의 동기식 FIFO 파이프라인으로 연결했을 때 정상적으로 동작하는지 확인한다.

- 128-frame callback 크기로 파일 입력 분할
- 48→16 kHz downsampling 결과를 입력 FIFO에 누적
- 256개의 16 kHz sample마다 STFT 및 GTCRN ONNX 실행
- 첫 ISTFT startup block을 silence로 유지하면서 시간축 보존
- 16→48 kHz upsampling 결과를 출력 FIFO에 저장
- 입력과 동일한 128-frame 크기로 출력
- `resample`, `identity`, `enhance` 세 경로의 구조 및 수치 검사
- 단계별 처리시간과 전체 callback deadline 측정
- 청취 가능한 48 kHz WAV 결과 생성

전체 처리 경로는 다음과 같다.

```text
48 kHz mono float32, 128-sample input block
    → 48→16 kHz Streaming resampler
    → 16 kHz input FIFO
    → 256 samples마다 Streaming STFT
    → GTCRN ONNX
    → Streaming ISTFT
    → 16→48 kHz Streaming resampler
    → 48 kHz output FIFO
    → 48 kHz mono float32, 128-sample output block
```

### 5.3 관련 파일

- 전체 파이프라인 인터페이스: `src/audio/gtcrn_streaming_pipeline.h`
- 전체 파이프라인 구현: `src/audio/gtcrn_streaming_pipeline.cpp`
- 전체 파이프라인 테스트: `src/gtcrn_streaming_pipeline_test.cpp`
- 실제 음성 raw 입력: `src/baseline_mix_48k_mono_float32.bin`
- GTCRN ONNX 모델: `third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx`
- 결과 디렉터리: `build/gtcrn_real_voice_results/`

Raw 입력 형식은 48 kHz, mono, little-endian float32이며 WAV header가 없는 파일이다.

결과 디렉터리에는 다음 파일이 생성된다.

- `pipeline_input_48k.bin`, `pipeline_input_48k.wav`
- `pipeline_resample_48k.bin`, `pipeline_resample_48k.wav`
- `pipeline_identity_48k.bin`, `pipeline_identity_48k.wav`
- `pipeline_enhanced_48k.bin`, `pipeline_enhanced_48k.wav`

`src` 아래의 raw 입력 파일은 용량과 재생성 가능 여부를 확인한 뒤 Git 저장 여부를 결정해야 한다. `build` 아래의 출력 파일은 실행할 때 다시 생성되므로 Git에 포함하지 않는다.

### 5.4 테스트 조건

| 항목 | 설정 |
|---|---:|
| 입력 원본 sample 수 | 468,906 |
| 원본 재생시간 | 약 9.7689초 |
| Callback 정렬 후 sample 수 | 468,992 |
| 끝부분 zero padding | 86 samples, 약 1.7917 ms |
| 장치 형식 | 48 kHz, mono float32 |
| GTCRN 형식 | 16 kHz, mono float32 |
| Callback 크기 | 128 samples |
| Callback budget | 2.6667 ms |
| 총 callback | 3,664 |
| ONNX intra-op threads | 1 |
| ONNX warm-up | 100 frames |
| Enhance 반복 횟수 | 1 |
| 시작 출력 silence | 640 samples, 13.3333 ms |

입력 sample 수 468,906은 128로 나누어떨어지지 않으므로 마지막 callback을 완성하기 위해 86개의 zero sample을 추가했다. 이 padding은 입력 끝에만 존재하며 중간 callback의 연속성에는 영향을 주지 않는다.

### 5.5 실행 명령

```powershell
.\build\Release\gtcrn_streaming_pipeline_test.exe `
  --input .\src\baseline_mix_48k_mono_float32.bin `
  --callback-frames 128 `
  --warmup-frames 100 `
  --repetitions 1 `
  --threads 1 `
  --dump-dir .\build\gtcrn_real_voice_results
```

### 5.6 실행 결과 원문

```text
[GTCRN C++ Streaming Pipeline test]
Model: "C:\voice_project\third_party\gtcrn\stream\onnx_models\gtcrn_simple.onnx"
Format: 48000 Hz mono float -> 16000 Hz GTCRN -> 48000 Hz mono float
Callback frames: 128 (2.666667 ms)
Original/padded input samples: 468906/468992
End padding samples: 86
Enhance repetitions: 1
Measured callbacks: 3664
Startup silence: 640 samples (13.333333 ms)
Output delay used for comparison (resample/identity): 766/1534 samples
Enhance first-pass counts (callbacks/down/model/STFT/ONNX/up/output): 3664/156331/610/610/610/468480/468992
Enhance ISTFT valid/startup blocks: 609/1
Enhance FIFO remaining (input/output): 171/128
Enhance FIFO high-water (input/output): 256/768
Enhance FIFO overflow (input/output): 0/0
Enhance FIFO underflow (input/output): 0/0
Resample round-trip max/mean/RMS error: 3.30843031e-03/6.75915444e-05/1.27418501e-04
Identity round-trip max/mean/RMS error: 3.30843404e-03/6.76347096e-05/1.27505287e-04
Enhance reset max error: 0.00000000e+00
Identity/enhance waveform RMS difference: 5.02060864e-02
Downsample callback mean/P50/P95/P99/max: 0.0116/0.0115/0.0119/0.0152/0.0323 ms
STFT model-frame mean/P50/P95/P99/max: 0.0056/0.0054/0.0059/0.0110/0.0137 ms
ONNX model-frame mean/P50/P95/P99/max: 1.0349/1.0261/1.1138/1.1749/1.4366 ms
ISTFT model-frame mean/P50/P95/P99/max: 0.0065/0.0063/0.0070/0.0120/0.0245 ms
Upsample model-frame mean/P50/P95/P99/max: 0.0543/0.0545/0.0560/0.0620/0.1087 ms
Full callback mean/P50/P95/P99/max: 0.1958/0.0120/1.1167/1.1889/1.5167 ms
Callback budget: 2.6667 ms
Callback RTF: 0.0734
Deadline misses: 0/3664 (0.0000%)
All output/state finite: yes

[Checks]
Resample structure/counts: PASS
Identity structure/counts: PASS
Enhance structure/counts: PASS
Startup silence: PASS
Resample/identity round-trip: PASS
Enhance reset reproducibility: PASS
GTCRN changed waveform: PASS
Callback timing: PASS
Finite values: PASS
Diagnostic dumps: "C:\voice_project\build\gtcrn_real_voice_results"
GTCRN C++ Streaming Pipeline test passed.
```

### 5.7 데이터 흐름과 FIFO 결과

| 측정 항목 | 결과 | 판정 |
|---|---:|---|
| Callback | 3,664 | PASS |
| Downsampled 16 kHz samples | 156,331 | PASS |
| 256-sample model blocks | 610 | PASS |
| STFT frames | 610 | PASS |
| GTCRN ONNX frames | 610 | PASS |
| ISTFT valid/startup blocks | 609 / 1 | PASS |
| Upsampled 48 kHz samples | 468,480 | PASS |
| Device output samples | 468,992 | PASS |
| 종료 시 입력/출력 FIFO 잔량 | 171 / 128 | PASS |
| 입력/출력 FIFO 최고 점유량 | 256 / 768 | PASS |
| 입력/출력 FIFO overflow | 0 / 0 | PASS |
| 입력/출력 FIFO underflow | 0 / 0 | PASS |

`156,331 / 256 = 610`이며 나머지는 171이므로 종료 시 입력 FIFO에 171개의 16 kHz sample이 남는 것이 정상이다. 610개 model block은 각각 768개의 48 kHz sample을 생성하여 총 468,480 samples가 된다.

출력 FIFO는 시작 시 640개의 silence로 초기화된다. 전체 처리 후 출력 FIFO 잔량은 다음 식과 일치한다.

```text
640 startup samples
+ 468,480 generated samples
- 468,992 consumed samples
= 128 remaining samples
```

따라서 FIFO 잔량은 sample 누락을 의미하지 않으며, 시작 지연과 마지막 불완전 model hop에 따른 정상적인 스트리밍 상태다.

### 5.8 파형 오차와 GTCRN 출력 결과

| 측정 항목 | 최대 오차 | 평균 오차 | RMS 오차 | 판정 |
|---|---:|---:|---:|---|
| Resample round-trip | `3.30843031e-03` | `6.75915444e-05` | `1.27418501e-04` | PASS |
| Identity round-trip | `3.30843404e-03` | `6.76347096e-05` | `1.27505287e-04` | PASS |

Resample 경로는 출력에서 766 samples, identity 경로는 1,534 samples를 지연 보정한 뒤 입력과 비교했다.

| 경로 | 비교 지연 | 시간 |
|---|---:|---:|
| Resample | 766 samples | 약 15.9583 ms |
| Identity/Enhance 구조 | 1,534 samples | 약 31.9583 ms |

Identity RMS 오차는 약 `1.28e-4`로 허용 기준 `1e-3`보다 약 7.84배 작다. 리샘플링과 STFT/ISTFT를 모두 통과한 파형이 입력과 수치적으로 가깝게 복원되었다.

Identity와 enhance 출력 사이의 RMS 차이는 `5.02060864e-02`다. 이는 GTCRN 경로가 identity와 다른 파형을 생성했음을 확인하지만, 이 값만으로 잡음 제거 품질이 우수하다고 판단할 수는 없다. 실제 품질은 `pipeline_input_48k.wav`와 `pipeline_enhanced_48k.wav`의 청취 비교 및 추후 객관적 음질 지표로 평가해야 한다.

### 5.9 처리시간 결과

| 처리 구간 | 평균 | P50 | P95 | P99 | 최대 |
|---|---:|---:|---:|---:|---:|
| Downsample/callback | 0.0116 ms | 0.0115 ms | 0.0119 ms | 0.0152 ms | 0.0323 ms |
| STFT/model frame | 0.0056 ms | 0.0054 ms | 0.0059 ms | 0.0110 ms | 0.0137 ms |
| ONNX/model frame | 1.0349 ms | 1.0261 ms | 1.1138 ms | 1.1749 ms | 1.4366 ms |
| ISTFT/model frame | 0.0065 ms | 0.0063 ms | 0.0070 ms | 0.0120 ms | 0.0245 ms |
| Upsample/model frame | 0.0543 ms | 0.0545 ms | 0.0560 ms | 0.0620 ms | 0.1087 ms |
| Full callback | 0.1958 ms | 0.0120 ms | 1.1167 ms | 1.1889 ms | 1.5167 ms |

| 전체 지표 | 결과 |
|---|---:|
| Callback budget | 2.6667 ms |
| Callback RTF | 0.0734 |
| 평균 예산 사용률 | 약 7.34% |
| Full callback P99 여유 | 약 1.4778 ms |
| Full callback 최대 기준 여유 | 약 1.1500 ms |
| Deadline miss | 0 / 3,664 |

P50 callback은 0.0120 ms로 매우 짧고 P95부터 약 1.12 ms로 증가한다. 이는 모델 입력 256 samples가 모이는 callback에서만 STFT/ONNX/ISTFT/up 작업이 실행되기 때문이다. 전체 callback P99와 최대값이 모두 2.6667 ms budget 안에 들어왔고 deadline miss는 없었다.

현재 가장 큰 연산 구간은 ONNX이며 평균 1.0349 ms, P99 1.1749 ms다. 단일 CPU thread에서도 이번 파일 기반 동기식 실행 조건에서는 callback budget을 만족했다.

### 5.10 검사 결과와 해석상 주의점

| 검사 | 결과 |
|---|---|
| Resample 구조 및 sample 수 | PASS |
| Identity 구조 및 sample 수 | PASS |
| Enhance 구조 및 sample 수 | PASS |
| Startup silence | PASS |
| Resample/identity round-trip | PASS |
| GTCRN 파형 변경 | PASS |
| Callback timing | PASS |
| 출력 및 상태 finite | PASS |

프로그램에는 `Enhance reset reproducibility: PASS`가 출력되었지만 이번 실행은 `--repetitions 1`이었다. 비교할 두 번째 pass가 없으므로 이 1회 결과의 `Enhance reset max error: 0`만으로는 실제 반복 동등성이 검증되지 않는다. 이후 같은 파일을 10회 반복한 결과는 5.12절에 별도로 기록했으며, 해당 테스트에서 reset 재현성을 실제로 확인했다.

또한 이번 테스트는 파일을 128 samples씩 빠르게 순차 처리한 동기식 시뮬레이션이다. 다음 항목은 아직 포함되지 않았다.

- Callback과 worker thread의 동시 실행
- 실제 2.6667 ms 간격의 pacing 및 Windows scheduling jitter
- Thread-safe SPSC FIFO
- 48 kHz stereo PCM16 장치 형식 변환
- WASAPI 독점·이벤트 모드 입출력
- 실제 장치에서 발생하는 dropout 및 buffer 오류
- 30초·120초·10분 장시간 안정성

### 5.11 1회 실행 판정

실제 음성 파일을 입력한 FIFO 기반 C++ 전체 GTCRN Streaming 파이프라인 테스트는 `PASS`다. 3,664개 callback에서 FIFO overflow/underflow와 deadline miss가 발생하지 않았고, 610개의 GTCRN frame이 정상적으로 처리되었으며 모든 출력과 상태가 유한값이었다.

현재 결과는 C++의 동기식 전체 데이터 경로가 연결되었음을 의미한다. 실제 오디오 callback에서 안전하게 동작한다고 확정하려면 다음 단계에서 ONNX 처리를 worker thread로 분리하고 실제 시간 pacing을 검증해야 한다.

### 5.12 실제 음성 Enhance 10회 반복 및 Reset 재현성 테스트

#### 5.12.1 결과 기록 시각

- 2026-08-23 17:50:44 KST (UTC+09:00)

#### 5.12.2 테스트 목적

동일한 실제 음성 입력을 enhance mode로 10회 처리하여 다음 사항을 추가로 확인했다.

- 각 pass 시작 전 전체 파이프라인 reset
- 첫 번째 enhance 출력과 이후 9개 출력의 수치적 재현성
- 반복 실행 중 FIFO 상태와 sample/frame 수 유지
- 더 많은 callback에서 P95/P99와 최대 처리시간 이상치 확인
- 출력 및 GTCRN cache의 NaN/Inf 발생 여부

#### 5.12.3 실행 명령

```powershell
.\build\Release\gtcrn_streaming_pipeline_test.exe `
  --input .\src\baseline_mix_48k_mono_float32.bin `
  --callback-frames 128 `
  --warmup-frames 100 `
  --repetitions 10 `
  --threads 1 `
  --dump-dir .\build\gtcrn_real_voice_results
```

#### 5.12.4 실행 결과 원문

```text
[GTCRN C++ Streaming Pipeline test]
Model: "C:\voice_project\third_party\gtcrn\stream\onnx_models\gtcrn_simple.onnx"
Format: 48000 Hz mono float -> 16000 Hz GTCRN -> 48000 Hz mono float
Callback frames: 128 (2.666667 ms)
Original/padded input samples: 468906/468992
End padding samples: 86
Enhance repetitions: 10
Measured callbacks: 36640
Startup silence: 640 samples (13.333333 ms)
Output delay used for comparison (resample/identity): 766/1534 samples
Enhance first-pass counts (callbacks/down/model/STFT/ONNX/up/output): 3664/156331/610/610/610/468480/468992
Enhance ISTFT valid/startup blocks: 609/1
Enhance FIFO remaining (input/output): 171/128
Enhance FIFO high-water (input/output): 256/768
Enhance FIFO overflow (input/output): 0/0
Enhance FIFO underflow (input/output): 0/0
Resample round-trip max/mean/RMS error: 3.30843031e-03/6.75915444e-05/1.27418501e-04
Identity round-trip max/mean/RMS error: 3.30843404e-03/6.76347096e-05/1.27505287e-04
Enhance reset max error: 0.00000000e+00
Identity/enhance waveform RMS difference: 5.02060864e-02
Downsample callback mean/P50/P95/P99/max: 0.0113/0.0112/0.0116/0.0154/0.0405 ms
STFT model-frame mean/P50/P95/P99/max: 0.0054/0.0052/0.0056/0.0095/0.0420 ms
ONNX model-frame mean/P50/P95/P99/max: 1.0037/0.9869/1.0724/1.2355/2.9715 ms
ISTFT model-frame mean/P50/P95/P99/max: 0.0062/0.0060/0.0065/0.0111/0.0240 ms
Upsample model-frame mean/P50/P95/P99/max: 0.0529/0.0523/0.0549/0.0720/0.1405 ms
Full callback mean/P50/P95/P99/max: 0.1899/0.0117/1.0739/1.1426/3.0549 ms
Callback budget: 2.6667 ms
Callback RTF: 0.0712
Deadline misses: 1/36640 (0.0027%)
All output/state finite: yes

[Checks]
Resample structure/counts: PASS
Identity structure/counts: PASS
Enhance structure/counts: PASS
Startup silence: PASS
Resample/identity round-trip: PASS
Enhance reset reproducibility: PASS
GTCRN changed waveform: PASS
Callback timing: PASS
Finite values: PASS
Diagnostic dumps: "C:\voice_project\build\gtcrn_real_voice_results"
GTCRN C++ Streaming Pipeline test passed.
```

#### 5.12.5 Reset 및 구조 안정성 결과

| 측정 항목 | 결과 | 판정 |
|---|---:|---|
| Enhance 반복 횟수 | 10 | PASS |
| 총 측정 callback | 36,640 | PASS |
| 총 GTCRN ONNX frame | 6,100 | PASS |
| Enhance reset 최대 오차 | `0.00000000e+00` | PASS |
| 입력/출력 FIFO overflow | 0 / 0 | PASS |
| 입력/출력 FIFO underflow | 0 / 0 | PASS |
| 모든 출력 및 상태 finite | yes | PASS |

첫 pass의 enhance 출력과 reset 후 실행한 9개 pass의 출력이 완전히 동일했다. 따라서 down/up FIR history, 입력·출력 FIFO, STFT/ISTFT 상태 및 GTCRN recurrent cache가 reset 후 동일한 초기 상태로 돌아가는 것을 실제 반복 비교로 확인했다.

각 pass의 first-pass 구조는 callback 3,664개, downsampled sample 156,331개, GTCRN frame 610개, 출력 sample 468,992개로 유지되었다. 10회 전체로는 GTCRN ONNX 추론을 총 6,100회 실행했다.

#### 5.12.6 10회 처리시간 결과

| 처리 구간 | 평균 | P50 | P95 | P99 | 최대 |
|---|---:|---:|---:|---:|---:|
| Downsample/callback | 0.0113 ms | 0.0112 ms | 0.0116 ms | 0.0154 ms | 0.0405 ms |
| STFT/model frame | 0.0054 ms | 0.0052 ms | 0.0056 ms | 0.0095 ms | 0.0420 ms |
| ONNX/model frame | 1.0037 ms | 0.9869 ms | 1.0724 ms | 1.2355 ms | 2.9715 ms |
| ISTFT/model frame | 0.0062 ms | 0.0060 ms | 0.0065 ms | 0.0111 ms | 0.0240 ms |
| Upsample/model frame | 0.0529 ms | 0.0523 ms | 0.0549 ms | 0.0720 ms | 0.1405 ms |
| Full callback | 0.1899 ms | 0.0117 ms | 1.0739 ms | 1.1426 ms | 3.0549 ms |

| 전체 지표 | 결과 |
|---|---:|
| Callback budget | 2.6667 ms |
| Callback RTF | 0.0712 |
| 평균 예산 사용률 | 약 7.12% |
| Full callback P99 여유 | 약 1.5241 ms |
| Full callback 최대 초과 | 약 0.3882 ms |
| Deadline miss | 1 / 36,640, 약 0.0027% |

P99 callback 시간은 1.1426 ms로 budget보다 약 1.5241 ms 빠르다. 따라서 전체 callback의 99%는 충분한 처리 여유를 유지했다.

그러나 최대 ONNX 시간이 2.9715 ms까지 증가하면서 해당 callback의 전체 시간이 3.0549 ms가 되었고, 2.6667 ms deadline을 약 0.3882 ms 초과한 callback이 한 번 발생했다. 현재 프로그램은 P99가 budget 안이고 deadline miss 비율이 1% 이하이면 timing 검사를 PASS로 판정하므로 최종 결과는 PASS다.

이 한 번의 이상치는 파일을 실제 시간 간격 없이 실행한 Windows 환경의 일시적인 thread scheduling 또는 ONNX Runtime 실행시간 변동일 가능성이 있다. 원인을 단정할 수는 없지만, ONNX를 실제 오디오 callback에서 직접 실행하면 드물게 dropout을 만들 수 있음을 보여준다. 따라서 다음 단계에서 callback과 GTCRN worker thread를 분리해야 한다는 근거가 된다.

#### 5.12.7 1회와 10회 결과 비교

| 지표 | 1회 | 10회 | 해석 |
|---|---:|---:|---|
| Measured callbacks | 3,664 | 36,640 | 표본 10배 증가 |
| ONNX 평균 | 1.0349 ms | 1.0037 ms | 소폭 감소 |
| ONNX P99 | 1.1749 ms | 1.2355 ms | 소폭 증가 |
| ONNX 최대 | 1.4366 ms | 2.9715 ms | 드문 이상치 확인 |
| Full callback 평균 | 0.1958 ms | 0.1899 ms | 소폭 감소 |
| Full callback P99 | 1.1889 ms | 1.1426 ms | 소폭 감소 |
| Full callback 최대 | 1.5167 ms | 3.0549 ms | Budget 초과 이상치 1회 |
| Deadline miss | 0 / 3,664 | 1 / 36,640 | 0.0027% |
| Reset 최대 오차 | 비교 불가 | 0 | 10회에서 실제 검증 |

평균과 P99는 안정적으로 유지되었지만 측정 표본이 늘어나면서 최대값 이상치가 한 번 관찰되었다. 실시간 오디오 안정성을 판단할 때 평균이나 P99만 확인하지 않고 최대값, deadline miss 및 FIFO 보호 구조를 함께 확인해야 한다.

### 5.13 실제 음성 전체 파이프라인 종합 판정

실제 음성 기반 동기식 전체 파이프라인과 10회 반복 reset 테스트는 모두 `PASS`다. 데이터 구조, sample/frame 수, FIFO 상태, 파형 복원, reset 재현성과 수치 안정성에는 문제가 발견되지 않았다.

다만 36,640개 callback 중 한 번의 deadline miss가 확인되었으므로 동기식으로 ONNX를 callback 안에서 실행하는 구조를 최종 실시간 구조로 사용해서는 안 된다. 다음 단계는 callback에서 고정 시간 FIFO 작업만 수행하고, GTCRN 추론을 별도의 worker thread로 옮기는 것이다.

---

## 6. 다음 C++ 통합 테스트 계획

### 6.1 Callback/worker thread 분리 및 SPSC FIFO

다음 단계에서는 오디오 callback이 ONNX Runtime을 직접 실행하지 않도록 역할을 분리한다.

```text
Callback thread
    → 48 kHz input SPSC FIFO
        → GTCRN worker thread
            → 48/16 resampling
            → STFT → ONNX → ISTFT
            → 16/48 resampling
        → 48 kHz output SPSC FIFO
    → Callback thread output
```

현재 `FixedAudioFifo`는 단일 thread용이므로 callback과 worker가 동시에 접근하면 data race가 발생한다. Atomic read/write index를 사용하는 single-producer/single-consumer FIFO를 구현하고 다음 항목을 검증해야 한다.

- Producer/consumer sample 순서 보존
- Lock과 처리 중 동적 메모리 할당 방지
- FIFO overflow/underflow
- Worker 처리시간과 FIFO 수위 변화
- Stop/reset 시 thread 안전성
- 장시간 실행 후 sample 누락 및 중복

### 6.2 이후 단계

Worker/SPSC 구조 검증 후 다음 순서로 진행한다.

1. 2.6667 ms callback 주기의 실제 시간 pacing 테스트
2. WASAPI 독점·이벤트 모드 실제 입출력 연결
3. Raw/identity/GTCRN 모드별 30초 및 120초 단기 안정성 테스트
4. GTCRN 10분 1회 및 10분 연속 5회 안정성 테스트
5. GTCRN hop을 160 또는 128 samples로 축소하기 위한 모델 재학습·ONNX 재변환

실제 물리적 왕복 지연 측정은 현재 개발 순서에서 제외하고, 필요한 입출력 연결 환경이 준비된 뒤 별도 단계로 진행한다.

---

## 7. C++ 통합 테스트 이력

| 날짜 | 테스트 | 결과 | 핵심 지표 |
|---|---|---|---|
| 2026-08-23 | GTCRN C++ ONNX 오프라인 프레임 동등성 | PASS | Python/C++ 최대 오차 0, P99 1.2831 ms, deadline miss 0/6,110 |
| 2026-08-23 | GTCRN C++ Streaming STFT/ISTFT 전체 파형 동등성 | PASS | Enhanced 최대 오차 8.94e-8, pipeline P99 1.1664 ms, deadline miss 0/6,110 |
| 2026-08-23 | 48↔16 kHz C++ Streaming 리샘플러 | PASS | 10 kHz -81.94 dB, round-trip RMS 1.46e-4, P99 0.0211 ms, deadline miss 0/7,500 |
| 2026-08-23 | 실제 음성 기반 FIFO 전체 GTCRN Streaming 파이프라인 | PASS | 610 ONNX frames, full callback P99 1.1889 ms, FIFO 오류 0, deadline miss 0/3,664 |
| 2026-08-23 | 실제 음성 전체 GTCRN 파이프라인 10회 reset 반복 | PASS | Reset 최대 오차 0, full callback P99 1.1426 ms, deadline miss 1/36,640 |
| 2026-08-23 | Lock-free SPSC audio block queue 100만 block 동시성 | PASS | 128,000,000 samples 순서·내용 일치, 최종 queue 0, timeout 0 |

---

## 8. Lock-free SPSC audio block queue 테스트

### 8.1 결과 기록 시각

- 2026-08-23 18:24:15 KST (UTC+09:00)

### 8.2 테스트 목적과 관련 파일

동기식 전체 파이프라인 10회 테스트에서 36,640개 callback 중 한 번의 deadline miss가 발생했다. ONNX 최대 처리시간 2.9715 ms가 2.6667 ms callback budget을 넘어선 것이 원인이므로, 다음 구조에서는 callback이 ONNX를 직접 실행하지 않고 worker thread와 고정 크기 block만 교환해야 한다.

관련 파일은 다음과 같다.

- `src/audio/spsc_audio_block_queue.h`: 고정 크기 header-only SPSC queue
- `src/spsc_audio_block_queue_test.cpp`: 단일 thread 경계 검사 및 producer/consumer 동시성 검사
- `CMakeLists.txt`: `spsc_audio_block_queue_test` 실행 대상

### 8.3 Queue 설계

기본 `RealtimeSpscAudioBlockQueue`는 128 float samples를 한 block으로 하고 최대 16 blocks를 저장한다. 이는 48 kHz 기준 block당 약 2.6667 ms, 전체 용량 약 42.6667 ms에 해당한다.

Queue는 단조 증가하는 atomic write/read position을 사용하며 물리 slot은 position modulo 16으로 선택한다. Producer가 slot 복사를 마친 뒤 release-store로 publish하고 consumer가 acquire-load로 확인한다. Consumer도 복사를 마친 후 read position을 release-store하여 producer가 해당 slot을 재사용할 수 있게 한다.

다음 실시간 안전 조건을 적용했다.

- producer 한 개, consumer 한 개로 사용 범위 제한
- mutex와 condition variable 미사용
- 처리 중 heap allocation 미사용
- full/empty 상태에서 즉시 실패하는 non-blocking API
- 지정한 16개 slot 전체 사용
- atomic position의 compile-time lock-free 확인
- read/write position을 서로 다른 64-byte cache line에 배치
- 실행 중 `clear` 금지, worker 정지 후 control thread에서만 reset

### 8.4 검사 항목

테스트는 다음 항목을 독립적으로 검사한다.

1. 초기 empty, size, free-space와 공개 상수
2. nullptr push/pop 거부와 실패 시 output 비파괴
3. 전체 용량 사용 및 full 상태에서 미소비 block 보호
4. FIFO 순서와 수천 회 ring slot wrap-around
5. Silence block, discard, clear와 reset 후 재사용
6. 실제 producer/consumer thread의 sample 단위 무결성
7. Timeout, 최종 position과 종료 시 empty 상태

동시성 검사는 block sequence와 sample index로 결정적 float pattern을 생성한다. Consumer가 128개 sample을 모두 다시 계산해 비교하므로 block 누락·중복·순서 변경뿐 아니라 부분 복사도 검출할 수 있다.

### 8.5 빌드 및 실행 명령

```powershell
cmake --build .\build --config Release --target spsc_audio_block_queue_test

.\build\Release\spsc_audio_block_queue_test.exe `
  --blocks 1000000 `
  --timeout-seconds 30
```

기본 `--blocks` 값은 250,000이며 더 긴 stress test가 필요하면 이 값만 증가시키면 된다.

### 8.6 100만 block 실행 결과

```text
[SPSC Audio Block Queue test]
Block format: 128 float samples
Queue capacity: 16 blocks / 2048 samples
Concurrent transfer: 1000000 blocks / 128000000 samples
Timeout: 30 s

[Concurrent statistics]
Elapsed: 301.678 ms
Produced/consumed blocks: 1000000/1000000
Final producer/consumer position: 1000000/1000000
Final queue size: 0 blocks
Observed queue high-water: 16/16 blocks
Producer full retries: 389668
Consumer empty retries: 8101
Throughput: 3314793.692 blocks/s, 424293592.603 samples/s
Failure reason: none

[Checks]
Initial state and invalid pointers: PASS
Full capacity and FIFO order: PASS
Sequential ring wrap-around: PASS
Silence/discard/clear/reuse: PASS
Concurrent SPSC data integrity: PASS
SPSC Audio Block Queue test passed.
```

### 8.7 결과 해석

100만 blocks, 총 1억 2,800만 samples가 생산 순서와 정확히 같은 값으로 소비됐다. Producer/consumer position이 모두 100만이고 종료 시 queue가 비어 있으므로 block 누락이나 중복은 검출되지 않았다. 최대 queue 수위가 16/16까지 올라갔으므로 실제 full 상태에서도 미소비 데이터가 덮어써지지 않는 경로가 실행됐다.

Producer full retry와 consumer empty retry는 non-blocking API가 순간적인 thread 속도 차이를 정상적으로 반환한 횟수다. 이 stress test는 실제 오디오 pacing이 아니므로 retry 수와 처리량은 실시간 오디오 성능 지표로 해석하면 안 된다. 실제 구조의 overflow/underflow 여부는 다음 비동기 pacing 테스트에서 2.6667 ms callback 주기를 적용해 별도로 판정한다.

### 8.8 현재 판정과 다음 단계

SPSC queue 자체의 경계 조건, FIFO 순서, reset 및 동시 sample 무결성 검사는 `PASS`다. 다음 단계는 input/output queue 두 개와 `GtcrnStreamingPipeline`을 소유하는 worker processor를 구현하고, callback 역할을 하는 pacing thread가 ONNX를 직접 호출하지 않는지 검증하는 것이다.
