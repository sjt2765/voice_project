# GTCRN Offline 및 Streaming 기준선 실험 결과

## 1. 실험 목적

본 실험은 GTCRN을 실제 저지연 오디오 파이프라인에 통합하기 전에 다음 항목을 확인하기 위해 수행했다.

- 공식 사전 학습 모델이 현재 환경에서 정상적으로 추론되는지 확인
- 전체 음원 단위 Offline 추론 성능 측정
- 상태 캐시를 유지하는 프레임 단위 Streaming 추론의 정상 동작 확인
- ONNX Runtime CPU 추론 및 파형 블록 단위 Streaming frontend 검증
- CPU와 CUDA의 처리시간 및 실시간 처리 가능성 비교
- Offline 추론과 Streaming 추론 결과가 수치적으로 일치하는지 검증

현재 Streaming 실험은 실제 마이크 입력이 아니라 기존 테스트 음원 `baseline_mix.wav`를 사용한다. PyTorch 기준선은 전체 STFT를 미리 계산한 모델 수준의 Streaming이고, ONNX 파형 블록 테스트는 파일을 256 samples씩 공급하여 Streaming STFT·추론·ISTFT·overlap-add를 순차 실행한다.

## 2. 실험 환경

| 항목 | 설정 |
|---|---|
| 운영체제 | Windows |
| Python | 3.10.20 |
| Conda 환경 | `gtcrn-repro-clean` |
| NumPy | 1.24.4 |
| PyTorch | 1.11.0+cu113 |
| CUDA Runtime | 11.3 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| GTCRN 소스 | `third_party/gtcrn` |
| GTCRN 커밋 | `502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73` |

사용한 테스트 코드는 다음과 같다.

- Offline 기준선: `experiments/gtcrn/gtcrn_baseline_test.py`
- PyTorch 모델 Streaming 기준선: `experiments/gtcrn/gtcrn_baseline_streaming_test.py`
- ONNX 모델 Streaming 기준선: `experiments/gtcrn/gtcrn_baseline_onnx_streaming_test.py`
- ONNX 파형 블록 Streaming: `experiments/gtcrn/gtcrn_onnx_audio_streaming_test.py`
- ONNX Real-time Pacing: `experiments/gtcrn/gtcrn_onnx_realtime_pacing_test.py`
- 입력 음원: `experiments/gtcrn/results/baseline_mix.wav`

## 3. 공통 오디오 및 STFT 설정

| 항목 | 값 | 시간 환산 |
|---|---:|---:|
| Sample rate | 16,000 Hz | - |
| FFT 크기 | 512 samples | 32 ms |
| Window 크기 | 512 samples | 32 ms |
| Hop 크기 | 256 samples | 16 ms |
| Window 함수 | Square-root Hann | - |
| STFT `center` | `true` | 입력 양쪽에 padding 사용 |
| 입력 채널 | Mono | - |
| 입력 길이 | 156,302 samples | 9.768875 s |

GTCRN 모델의 파라미터 수는 총 48,245개이며, 이 중 학습 가능한 파라미터는 23,669개이다.

주의할 점은 Offline과 Streaming 실험이 서로 다른 공식 체크포인트 파일을 사용한다는 것이다.

| 실험 | 체크포인트 | 파일 크기 |
|---|---|---:|
| Offline | `third_party/gtcrn/checkpoints/model_trained_on_dns3.tar` | 579,819 bytes |
| Streaming | `third_party/gtcrn/stream/onnx_models/model_trained_on_dns3.tar` | 737,323 bytes |

따라서 Offline과 Streaming 결과의 출력 RMS를 직접 비교해 모델 품질 차이로 해석하면 안 된다. Streaming 실험 내부의 Offline/Streaming 동등성 검사는 동일한 Streaming 체크포인트를 사용해 수행된다.

## 4. Offline 기준선 실험

### 4.1 동작 방식

Offline 테스트는 약 9.77초 길이의 전체 음원을 한 번에 처리한다.

1. 전체 파형에 STFT 수행
2. 전체 스펙트럼을 GTCRN 모델에 입력
3. 전체 출력 스펙트럼에 ISTFT 수행
4. 입력과 동일한 길이로 복원

측정값에는 파일 읽기와 WAV 저장 시간은 포함하지 않았으며, STFT·모델·ISTFT 처리시간만 포함했다. CPU와 CUDA 모두 10회 워밍업 후 30회 측정했다.

### 4.2 처리시간 결과

단위는 밀리초(ms)이다.

| 장치/구간 | 평균 | P50 | P95 | P99 | 최대 |
|---|---:|---:|---:|---:|---:|
| CPU STFT | 1.569 | 1.022 | 1.935 | 10.976 | 14.637 |
| CPU 모델 | 286.826 | 286.054 | 307.638 | 313.075 | 314.462 |
| CPU ISTFT | 5.677 | 5.613 | 6.885 | 7.279 | 7.317 |
| **CPU 전체** | **294.072** | **292.794** | **318.038** | **328.011** | **330.040** |
| CUDA STFT | 0.178 | 0.155 | 0.332 | 0.363 | 0.368 |
| CUDA 모델 | 70.851 | 69.216 | 80.889 | 82.663 | 83.312 |
| CUDA ISTFT | 0.952 | 0.876 | 1.698 | 1.811 | 1.840 |
| **CUDA 전체** | **71.981** | **70.540** | **82.285** | **83.896** | **84.433** |

### 4.3 요약 지표

| 항목 | CPU | CUDA |
|---|---:|---:|
| 입력 길이 | 9.768875 s | 9.768875 s |
| 평균 전체 처리시간 | 294.072 ms | 71.981 ms |
| RTF | 0.030103 | 0.007368 |
| 입력 RMS | 0.084977 | 0.084977 |
| 출력 RMS | 0.063709 | 0.063708 |
| 출력 길이 | 156,302 samples | 156,302 samples |
| 출력 유한값 검사 | 통과 | 통과 |
| CUDA peak allocated | - | 28,378,624 bytes |

RTF가 1보다 작으므로 두 환경 모두 음원 길이보다 빠르게 전체 파일을 처리했다. CUDA는 평균 전체 처리시간 기준 CPU보다 약 4.09배 빨랐다.

다만 이 결과는 전체 음원을 한 번에 처리했을 때의 처리량이다. 여러 프레임을 한 번에 계산할 수 있어 GPU 활용도가 높으므로, 한 프레임씩 처리하는 실시간 Streaming 지연시간을 의미하지 않는다.

## 5. Streaming 기준선 실험

### 5.1 동작 방식

Streaming 테스트는 `baseline_mix.wav` 전체에 STFT를 먼저 수행한 뒤, 생성된 스펙트럼을 시간축 기준으로 한 프레임씩 모델에 전달한다.

- 패스당 스펙트럼 프레임 수: 611
- 측정 반복 횟수: 10회
- 총 측정 프레임 수: 6,110
- 워밍업 프레임: 100
- 모델 입력/출력 shape: `(1, 257, 1, 2)`
- 프레임 처리시간 예산: 16 ms

마지막 차원 크기 2는 복소 스펙트럼의 실수부와 허수부를 나타낸다. 모델은 프레임 사이에서 다음 캐시를 유지한다.

| 캐시 | Shape | 역할 |
|---|---|---|
| Convolution cache | `(2, 1, 16, 16, 33)` | 이전 합성곱 상태 유지 |
| TRA cache | `(2, 3, 1, 1, 16)` | 시간축 관련 상태 유지 |
| Inter cache | `(2, 1, 33, 16)` | 프레임 간 상태 유지 |

각 반복 실행 전에는 캐시를 초기화했으며, 실행 중 모든 캐시와 출력에 비정상 수치가 없는지 검사했다.

중요하게도 이 코드는 `baseline_mix.wav`의 파형을 256 samples씩 잘라 완전한 오디오 스트리밍을 구현한 것이 아니다. 전체 음원 STFT를 미리 계산한 뒤 모델 부분만 한 프레임씩 실행한다. 한 스펙트럼 프레임은 512-sample window를 사용하며 인접 프레임과 256 samples만큼 이동한다.

### 5.2 Offline/Streaming 출력 동등성

동일한 Streaming 체크포인트에 대해 전체 스펙트럼 입력 방식과 프레임별 상태 캐시 입력 방식을 비교했다.

| 장치 | 비교 대상 | 최대 오차 | 평균 오차 | RMS 오차 | 상대 RMS 오차 | 허용 오차 | 결과 |
|---|---|---:|---:|---:|---:|---:|---|
| CPU | 스펙트럼 | 7.272e-6 | 1.803e-8 | 8.920e-8 | 1.244e-7 | 1.0e-4 | 통과 |
| CPU | 파형 | 8.941e-8 | 5.286e-9 | 8.346e-9 | 1.319e-7 | 1.0e-4 | 통과 |
| CUDA | 스펙트럼 | 5.509e-3 | 1.501e-5 | 7.294e-5 | 1.017e-4 | 1.0e-2 | 통과 |
| CUDA | 파형 | 4.287e-5 | 3.635e-6 | 5.419e-6 | 8.563e-5 | 1.0e-4 | 통과 |

CPU와 CUDA 모두 설정한 허용 오차 안에서 Offline 방식과 Streaming 방식이 일치했다. 따라서 상태 캐시 전달과 초기화 로직은 정상적으로 동작한다고 볼 수 있다.

CUDA의 오차가 CPU보다 큰 것은 GPU 연산 순서와 부동소수점 계산 차이의 영향으로 볼 수 있다. 파형 최대 오차도 허용 기준인 `1.0e-4` 이내이다.

### 5.3 프레임 처리시간 결과

| 장치 | 평균 | P50 | P95 | P99 | 최대 | RTF |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 8.109 ms | 7.848 ms | 9.334 ms | 11.535 ms | 31.625 ms | 0.506795 |
| CUDA | 8.379 ms | 7.647 ms | 11.474 ms | 12.596 ms | 22.711 ms | 0.523705 |

### 5.4 16 ms Deadline 결과

| 장치 | 측정 프레임 | Deadline miss | Miss 비율 | P99 기준 | 결과 |
|---|---:|---:|---:|---|---|
| CPU | 6,110 | 12 | 0.1964% | 16 ms 미만 | 통과, 경고 발생 |
| CUDA | 6,110 | 10 | 0.1637% | 16 ms 미만 | 통과, 경고 발생 |

두 장치 모두 P99 처리시간이 16 ms hop budget보다 짧아 테스트의 기본 통과 조건을 만족했다. 하지만 일부 프레임은 16 ms를 초과했다.

총 6,110프레임은 약 97.76초 분량이므로 CPU에서는 평균적으로 약 8.15초마다 한 번, CUDA에서는 약 9.78초마다 한 번꼴로 deadline miss가 발생한 셈이다. 실시간 오디오 콜백에서 직접 모델을 실행하면 이러한 순간적인 지연이 underrun이나 잡음으로 연결될 수 있다.

### 5.5 CPU와 CUDA 비교

- CPU가 평균, P95, P99 처리시간에서 CUDA보다 빨랐다.
- CUDA는 최대 처리시간과 deadline miss 횟수가 CPU보다 조금 낮았다.
- 현재 GTCRN은 매우 작은 모델이고 한 번에 한 프레임만 처리하므로 GPU 병렬 처리의 장점이 크지 않다.
- CUDA 측정은 입력 스펙트럼이 이미 GPU에 올라간 상태에서 수행됐다. 실제 시스템에서 필요한 CPU→GPU 입력 복사와 GPU→CPU 출력 복사 비용은 포함하지 않았다.

따라서 현재 결과만 보면 실시간 기준선은 CPU 실행을 우선하는 것이 합리적이다. Offline 전체 음원 처리에서는 CUDA가 훨씬 빨랐지만, 작은 프레임을 하나씩 처리하는 Streaming 환경에서는 같은 이점이 나타나지 않았다.

## 6. ONNX 파형 블록 Streaming 실험

### 6.1 실험 목적과 처리 구조

`gtcrn_onnx_audio_streaming_test.py`는 입력 WAV의 전체 STFT를 미리 계산하지 않고, 실제 오디오 콜백과 유사하게 256 samples씩 순서대로 처리한다.

```text
256-sample 입력 블록
    → 512-sample 입력 버퍼
    → Square-root Hann + RFFT
    → GTCRN ONNX Runtime CPU 추론
    → IRFFT + Square-root Hann
    → Overlap-add 및 정규화
    → 256-sample 출력 블록
```

실험 조건은 다음과 같다.

| 항목 | 값 |
|---|---:|
| 입력 음원 길이 | 156,302 samples, 9.768875 s |
| Sample rate | 16,000 Hz |
| 입력 블록 | 256 samples, 16 ms |
| STFT window | 512 samples, 32 ms |
| 패스당 블록 수 | 611 |
| 반복 횟수 | 10 |
| 총 측정 프레임 | 6,110 |
| 워밍업 | 100 frames |
| ONNX Runtime provider | CPUExecutionProvider |
| CPU thread | 1 |
| Frame deadline | 16 ms |

### 6.2 Causal 프레임 정렬

설정 JSON에는 학습 및 기존 기준선 조건인 `center=true`가 기록되어 있지만, 실제 Streaming frontend는 미래 전체 파형에 접근할 수 없기 때문에 `center=false` 방식으로 동작한다. 시작 시 입력 앞에 한 hop인 256 samples의 0을 배치하고, 이후 매번 새 입력 256 samples를 받아 512-sample 분석 프레임을 구성한다.

따라서 이 구현에는 구조적으로 한 hop인 16 ms의 lookahead가 있다. 모델 계산시간이 16 ms보다 훨씬 짧더라도 현재 frontend 설정만으로는 10 ms 이하 엔드투엔드 지연 목표를 달성할 수 없다.

### 6.3 구간별 평균 처리시간

| 처리 구간 | 평균 처리시간 | 전체 평균에서 차지하는 비율 |
|---|---:|---:|
| 입력 버퍼 갱신 | 0.0015 ms | 약 0.14% |
| Streaming STFT | 0.0117 ms | 약 1.06% |
| ONNX GTCRN 추론 | 1.0495 ms | 약 95.05% |
| Streaming ISTFT/overlap-add | 0.0399 ms | 약 3.62% |
| **전체 프레임** | **1.1042 ms** | **100%** |

전체 처리시간에는 입력 버퍼 갱신, NumPy RFFT, ONNX Runtime `session.run`, NumPy IRFFT 및 overlap-add가 포함된다. 파일 읽기와 WAV 저장 시간은 포함하지 않는다.

### 6.4 전체 프레임 지연시간 분포

| 평균 | P50 | P95 | P99 | 최대 | Hop budget | RTF |
|---:|---:|---:|---:|---:|---:|---:|
| 1.1042 ms | 1.0661 ms | 1.2454 ms | 1.7972 ms | 2.1452 ms | 16.0000 ms | 0.069013 |

| 측정 프레임 | Deadline miss | Miss 비율 | P99 기준 | 결과 |
|---:|---:|---:|---|---|
| 6,110 | 0 | 0.0000% | 16 ms 미만 | 통과 |

평균 전체 프레임 처리시간은 16 ms budget의 약 6.9%이며, 계산 처리량 기준 약 14.5배의 여유가 있다. P99는 1.7972 ms이고 최대값도 2.1452 ms로, 이번 파일 기반 실행에서는 16 ms를 초과한 프레임이 없었다.

기존 PyTorch CPU 모델 단독 Streaming 평균은 8.1087 ms였다. ONNX 파형 블록 테스트는 STFT와 ISTFT까지 포함했음에도 전체 평균이 1.1042 ms로 측정되어, 현재 CPU 배포 후보로는 ONNX Runtime이 더 적합하다.

### 6.5 Streaming frontend 정확성 검증

| 검증 항목 | 최대 오차 | RMS 오차 | 허용 최대 오차 | 결과 |
|---|---:|---:|---:|---|
| Streaming STFT vs batch causal STFT | 3.8146973e-6 | 1.0581562e-7 | 1.0e-4 | 통과 |
| Identity STFT→ISTFT 파형 복원 | 5.9604645e-8 | 4.8800438e-9 | 1.0e-4 | 통과 |

첫 번째 검사는 ring buffer에서 생성한 스펙트럼과 같은 causal 정렬의 batch STFT를 비교한다. 두 번째 검사는 GTCRN을 우회하고 STFT→ISTFT만 수행하여 원본 파형이 복원되는지 확인한다. 두 검사 모두 허용 오차보다 충분히 작으므로 프레임 정렬, window 적용, overlap-add 및 정규화 구현이 정상이라고 볼 수 있다.

입력과 출력 길이는 모두 156,302 samples로 일치했고 출력의 NaN/Inf 검사도 통과했다. 입력 RMS는 0.084977, GTCRN 출력 RMS는 0.063328이었다. RMS 감소만으로 잡음 제거 품질이 좋아졌다고 판정할 수는 없으며 별도의 음질 지표가 필요하다.

### 6.6 결과 해석과 주의사항

이번 결과로 다음 사항을 확인했다.

1. WAV를 256 samples씩 공급하는 파형 블록 Streaming 처리가 정상 동작한다.
2. Streaming STFT, ONNX 캐시 추론, Streaming ISTFT 및 overlap-add가 하나의 경로로 연결됐다.
3. 전체 처리시간 P99와 최대값이 모두 16 ms 이내였다.
4. 6,110프레임 동안 deadline miss가 발생하지 않았다.
5. 출력 길이, 유한값 검사 및 frontend 수치 검증이 모두 통과했다.

다만 이 테스트는 입력 블록을 16 ms 간격으로 기다리며 실행하는 real-time pacing 테스트가 아니라 파일을 가능한 빠르게 처리하는 시뮬레이션이다. WASAPI callback, 운영체제 thread scheduling, 장치 buffer, 48↔16 kHz resampling 및 실제 입출력 지연은 포함되지 않았다. 따라서 이 결과만으로 실제 장치에서도 deadline miss가 없거나 엔드투엔드 지연이 1.1042 ms라고 해석하면 안 된다.

## 7. ONNX Real-time Pacing 및 장시간 안정성 실험

### 7.1 실험 목적과 구조

`gtcrn_onnx_realtime_pacing_test.py`는 검증된 `OnnxAudioStreamer`를 producer-worker 구조로 실행한다. Main thread는 Windows 고해상도 Waitable Timer를 사용해 절대 시각 기준 16 ms 주기로 입력을 bounded queue에 넣고, worker thread는 Streaming STFT→ONNX GTCRN→Streaming ISTFT를 수행한다. 출력은 별도의 bounded queue를 거쳐 가상 playback callback이 소비한다.

측정 항목은 다음과 같다.

- Callback scheduling jitter와 callback 간격 오차
- Input/output queue 깊이 및 overflow
- Worker queue 대기시간과 STFT·ONNX·ISTFT 처리시간
- 예정 callback 시각 기준 deadline miss
- 가상 playback underflow 및 stale output
- Frame sequence 누락, cache 및 출력의 NaN/Inf

공통 조건은 16 kHz mono, 256-sample hop, 16 ms period, 512-sample window, ONNX Runtime CPU 1 thread, queue capacity 4, warm-up 100 frames이다. 입력 WAV는 장시간 동안 반복 사용하며 모델 cache는 음원 반복 경계에서 초기화하지 않는다.

### 7.2 30초 1회 결과

결과 파일: `gtcrn_realtime_pacing_20260822_015510_metrics.json`

| 항목 | 결과 |
|---|---:|
| 실행시간 | 30 s |
| Scheduled/Enqueued/Processed | 1,875 / 1,875 / 1,875 |
| Callback jitter 평균/P99/최대 | 0.5486 / 1.1333 / 1.5254 ms |
| Queue wait 평균/P99/최대 | 0.1481 / 0.3952 / 0.5599 ms |
| Worker 전체 평균/P99/최대 | 1.6284 / 2.9246 / 4.2434 ms |
| Callback period miss | 0 |
| Worker deadline miss | 0 |
| Input/Output overflow | 0 / 0 |
| Playback underflow | 0 |
| 최대 input queue 깊이 | 1 / 4 |
| 결과 | **PASS** |

고해상도 Waitable Timer 적용 후 callback jitter P99는 1.1333 ms였으며 모든 프레임이 손실 없이 처리됐다. 가장 늦은 worker frame도 4.2434 ms로 16 ms budget 안에 충분히 들어왔다.

### 7.3 10분 단독 1회 결과

결과 파일: `gtcrn_realtime_pacing_20260822_021019_metrics.json`

| 항목 | 결과 |
|---|---:|
| 실행시간 | 600 s |
| Scheduled/Enqueued/Processed | 37,500 / 37,500 / 37,500 |
| Callback jitter 평균/P99/최대 | 0.5289 / 1.1131 / 7.4877 ms |
| Queue wait 평균/P99/최대 | 0.1486 / 0.3475 / 1.4181 ms |
| Worker 전체 평균/P99/최대 | 1.6056 / 3.8985 / 6.6698 ms |
| Callback period miss | 0 |
| Worker deadline miss | 0 |
| Input/Output overflow | 0 / 0 |
| Playback underflow | 0 |
| 최대 input queue 깊이 | 1 / 4 |
| 결과 | **PASS** |

10분 동안 37,500프레임이 모두 처리됐고 deadline miss와 playback underflow가 없었다. Callback jitter 최대값은 7.4877 ms까지 상승했지만 해당 시점의 전체 경로가 playback deadline 전에 완료되어 실제 miss로 이어지지는 않았다.

### 7.4 10분 연속 5회 결과

| 회차 | 결과 파일 시각 | 결과 | Callback jitter 평균/P99/최대 | Worker 평균/P99/최대 | Deadline miss | Underflow |
|---:|---|---|---:|---:|---:|---:|
| 1 | `20260822_022452` | PASS | 0.5485 / 1.1220 / 1.9848 ms | 1.5344 / 4.4955 / 5.9874 ms | 0 | 0 |
| 2 | `20260822_023453` | **FAIL** | 0.5501 / 1.1189 / 12.8274 ms | 1.5024 / 4.4564 / 17.6548 ms | 2 | 1 |
| 3 | `20260822_024454` | PASS | 0.5580 / 1.1199 / 5.8544 ms | 1.5016 / 4.4700 / 5.7706 ms | 0 | 0 |
| 4 | `20260822_025456` | PASS | 0.5535 / 1.1238 / 2.5027 ms | 1.4990 / 4.5385 / 6.4955 ms | 0 | 0 |
| 5 | `20260822_030457` | PASS | 0.5509 / 1.1220 / 2.3378 ms | 1.5129 / 4.3834 / 6.7315 ms | 0 | 0 |

5회 집계 결과는 다음과 같다.

| 집계 항목 | 결과 |
|---|---:|
| 총 실행시간 | 약 50분, 3,000.083 s |
| 총 처리 프레임 | 187,500 |
| PASS | 4 / 5회 |
| Callback jitter 평균의 5회 평균 | 0.5522 ms |
| Callback jitter P99 범위 | 1.1189~1.1238 ms |
| 전체 Callback jitter 최대 | 12.8274 ms |
| Worker 평균의 5회 평균 | 1.5101 ms |
| Worker P99 범위 | 4.3834~4.5385 ms |
| 전체 Worker 최대 | 17.6548 ms |
| Deadline miss | 2 / 187,500, 약 0.001067% |
| Playback underflow | 1 / 187,500, 약 0.000533% |
| Input/Output overflow | 0 / 0 |

### 7.5 반복 2회차 실패 분석

반복 2회차는 평균이나 P99가 나빠진 것이 아니라 매우 드문 순간적인 outlier 때문에 실패했다.

| 지표 | 최대값 |
|---|---:|
| Callback jitter | 12.8274 ms |
| Worker queue wait | 13.9853 ms |
| ONNX 추론 | 17.2923 ms |
| Worker 전체 처리 | 17.6548 ms |
| 예정 callback부터 처리 완료 | 30.9110 ms |
| Deadline lateness | 14.9110 ms 늦음 |
| Playback ready margin | 최소 -0.4531 ms |

이 회차에서도 37,500프레임은 모두 enqueue 및 처리됐고 queue overflow, sequence 누락, NaN/Inf, worker 예외는 없었다. 그러나 2개 프레임이 예정 deadline을 넘었으며 그중 1개가 실제 가상 playback underflow와 stale output으로 이어졌다.

Callback jitter, queue wait 및 ONNX 호출이 같은 구간에서 크게 증가한 결과이므로 지속적인 연산량 부족보다는 Windows/Python thread scheduling, 순간적인 CPU 선점 또는 시스템 활동에 의한 일시 정지로 해석하는 것이 타당하다. 정상 4회에서 worker 최대값은 모두 6.7315 ms 이하였고 5회 모두 worker P99는 4.54 ms 이하로 안정적이었다.

### 7.6 Real-time Pacing 실험 결론

1. 고해상도 Waitable Timer 적용 후 일반적인 callback jitter P99는 약 1.12 ms로 안정화됐다.
2. 30초 1회와 10분 단독 1회는 모든 프레임과 deadline 조건을 통과했다.
3. 10분 연속 5회 중 4회는 완전히 통과했다.
4. 50분 동안 input/output queue overflow와 프레임 누락은 한 번도 없었다.
5. 반복 2회차에서 순간적인 scheduling/추론 outlier로 deadline miss 2회와 playback underflow 1회가 발생했다.
6. 평균 및 P99 처리량은 충분하지만 5회 모두 무결점인 hard real-time 안정성은 아직 입증되지 않았다.
7. 다음 테스트에서는 8 ms 또는 16 ms 이상 outlier의 frame sequence와 당시 callback jitter, queue wait 및 각 처리 단계 시간을 한 레코드로 저장해 원인 추적이 가능하도록 해야 한다.

이 Python pacing 테스트의 playback startup delay는 2 ticks, 즉 32 ms로 설정되어 있다. 따라서 처리 안정성 결과와 별개로 현재 구조는 10 ms 이하 엔드투엔드 지연 목표를 만족하지 않는다.

## 8. 현재 실험의 결론

1. 공식 GTCRN 체크포인트는 CPU와 CUDA에서 모두 정상적으로 추론된다.
2. Offline 추론 결과의 길이와 수치 유효성 검사가 통과했다.
3. 상태 캐시를 사용하는 프레임 단위 Streaming 모델 실행이 정상 동작한다.
4. Streaming 결과는 같은 체크포인트를 사용한 Offline 결과와 허용 오차 내에서 일치한다.
5. CPU와 CUDA 모두 P99 모델 처리시간은 16 ms hop budget 이내이다.
6. 일부 프레임에서 16 ms deadline miss가 발생하므로 현재 상태를 hard real-time 안전 상태로 볼 수는 없다.
7. 단일 프레임 Streaming 기준으로는 CUDA보다 CPU가 더 적합한 기준선이다.
8. ONNX Runtime 파형 블록 Streaming은 STFT와 ISTFT를 포함한 평균 1.1042 ms, P99 1.7972 ms를 기록했다.
9. 파일 기반 ONNX 파형 Streaming에서는 6,110프레임 동안 deadline miss가 발생하지 않았다.
10. Causal STFT와 identity overlap-add 정확성 검증이 모두 통과했다.
11. 고해상도 Timer 기반 30초 및 10분 단독 pacing 테스트는 deadline miss 없이 통과했다.
12. 10분 연속 5회에서는 4회 PASS, 1회 FAIL을 기록했으며 총 187,500프레임 중 deadline miss 2회와 playback underflow 1회가 발생했다.
13. 평균 및 P99 처리 성능은 충분하지만 매우 드문 scheduling outlier가 남아 있으므로 아직 hard real-time 안전 상태로 결론 내릴 수 없다.

또한 현재 설정의 hop 크기는 16 ms, window 크기는 32 ms이다. 따라서 모델 계산시간이 10 ms보다 짧더라도 이 설정 그대로는 10 ms 이하 엔드투엔드 지연 목표를 만족하기 어렵다. 목표 달성을 위해서는 추후 STFT window/hop 축소, causal 전처리, 모델 재학습 또는 별도의 저지연 frontend 설계가 필요하다.

## 9. 현재 측정에 포함되지 않은 항목

현재 결과는 GTCRN 모델 통합 전의 기준선이며 다음 요소는 포함하지 않는다.

- 실제 마이크 입력 및 스피커 출력
- WASAPI 입출력 버퍼 지연
- 48 kHz 장치 입력과 16 kHz 모델 사이의 resampling
- CPU와 GPU 사이의 실시간 프레임 복사 비용
- 실제 WASAPI event callback과 C++ worker scheduling 특성
- RNNoise 파이프라인과 GTCRN을 동일 조건에서 비교한 결과
- 정답 clean 음원을 이용한 PESQ, STOI, SI-SDR 등의 음질 지표
- 실제 물리적 왕복 지연시간

출력 RMS가 입력보다 낮다는 사실만으로 음질 향상이나 잡음 제거 성능을 판정할 수는 없다. 음질 검증에는 동일 발화의 clean reference와 객관적 품질 지표 또는 청취 평가가 필요하다.

## 10. 다음 단계

현재까지 ONNX Runtime CPU 모델 기준선, 파일 기반 파형 블록 Streaming STFT→GTCRN→ISTFT 연결, 고해상도 Timer 기반 30초 및 장시간 pacing 실험을 완료했다. 이후 권장 진행 순서는 다음과 같다.

1. Deadline을 초과한 frame의 sequence, callback jitter, queue wait, ONNX 및 전체 처리시간을 함께 기록하는 outlier trace를 추가한다.
2. 동일한 시스템 부하 조건에서 10분 연속 테스트를 재실행하여 드문 outlier의 재현 여부를 확인한다.
3. 48 kHz↔16 kHz Streaming resampler를 추가하고 resampling 시간을 별도로 측정한다.
4. Stereo 48 kHz 입력 downmix와 출력 upmix를 추가해 실제 장치 format을 모사한다.
5. ONNX Runtime 기반 C++ 추론 모듈을 작성한다.
6. WASAPI 입출력 스레드와 추론 worker를 분리하고 lock-free FIFO로 연결한다.
7. 전체 파이프라인에서 underrun/overflow, 처리시간 분포, 실제 왕복 지연 및 음질을 측정한다.
8. 최종적으로 10 ms 이하 목표를 위해 STFT 설정과 모델 구조를 수정하고 재학습한다.

오디오 콜백 안에서 추론을 직접 수행하기보다는 콜백은 입출력과 FIFO 전달만 담당하고, 별도의 worker thread가 GTCRN 추론을 수행하도록 구성하는 것이 안전하다.

## 11. 재현 명령어

프로젝트 루트에서 Conda 환경을 활성화한 뒤 실행한다.

```powershell
conda activate gtcrn-repro-clean
```

Offline CPU:

```powershell
python .\experiments\gtcrn\gtcrn_baseline_test.py --device cpu
```

Offline CUDA:

```powershell
python .\experiments\gtcrn\gtcrn_baseline_test.py --device cuda
```

Streaming CPU:

```powershell
python .\experiments\gtcrn\gtcrn_baseline_streaming_test.py --device cpu --warmup-frames 100 --repetitions 10
```

Streaming CUDA:

```powershell
python .\experiments\gtcrn\gtcrn_baseline_streaming_test.py --device cuda --warmup-frames 100 --repetitions 10
```

ONNX 파형 블록 Streaming CPU:

```powershell
python .\experiments\gtcrn\gtcrn_onnx_audio_streaming_test.py `
  --warmup-frames 100 `
  --repetitions 10 `
  --threads 1
```

Real-time pacing 30초:

```powershell
python .\experiments\gtcrn\gtcrn_onnx_realtime_pacing_test.py `
  --seconds 30 `
  --warmup-frames 100 `
  --threads 1 `
  --queue-capacity 4
```

Real-time pacing 10분:

```powershell
python .\experiments\gtcrn\gtcrn_onnx_realtime_pacing_test.py `
  --seconds 600 `
  --warmup-frames 100 `
  --threads 1 `
  --queue-capacity 4
```

## 12. 결과 파일

- Offline CPU 지표: `experiments/gtcrn/results/baseline_offline_cpu_metrics.json`
- Offline CUDA 지표: `experiments/gtcrn/results/baseline_offline_cuda_metrics.json`
- Streaming CPU 지표: `experiments/gtcrn/results/streaming_pytorch_cpu_metrics.json`
- Streaming CUDA 지표: `experiments/gtcrn/results/streaming_pytorch_cuda_metrics.json`
- Offline CPU 출력: `experiments/gtcrn/results/baseline_offline_cpu_enhanced.wav`
- Offline CUDA 출력: `experiments/gtcrn/results/baseline_offline_cuda_enhanced.wav`
- Streaming CPU 출력: `experiments/gtcrn/results/streaming_pytorch_cpu_enhanced.wav`
- Streaming CUDA 출력: `experiments/gtcrn/results/streaming_pytorch_cuda_enhanced.wav`
- ONNX 파형 Streaming CPU 지표: `experiments/gtcrn/results/streaming_onnx_audio_cpu_metrics.json`
- ONNX 파형 Streaming CPU 출력: `experiments/gtcrn/results/streaming_onnx_audio_cpu_enhanced.wav`
- Real-time pacing 30초 지표: `experiments/gtcrn/results/gtcrn_realtime_pacing_20260822_015510_metrics.json`
- Real-time pacing 10분 단독 지표: `experiments/gtcrn/results/gtcrn_realtime_pacing_20260822_021019_metrics.json`
- Real-time pacing 10분 연속 5회 지표: `experiments/gtcrn/results/gtcrn_realtime_pacing_20260822_022452_metrics.json`부터 `gtcrn_realtime_pacing_20260822_030457_metrics.json`까지 5개 파일

---

정리 기준일: 2026-08-22
