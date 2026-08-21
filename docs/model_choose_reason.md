# GTCRN 모델 선정 근거

## 1. 문서 목적

이 문서는 현재 실시간 음성 강화 프로젝트에서 RNNoise 다음 단계의 연구 및 교체
후보로 **GTCRN(Gated Temporal Convolutional Recurrent Network)**을 선정한 이유를
정리한다.

GTCRN은 현재 파이프라인에 그대로 넣어 사용하는 완성 모델로 선정한 것이 아니다.
RNNoise로 구축한 실시간 오디오 시스템을 기준선으로 유지하면서, GTCRN의
프런트엔드와 스트리밍 구조를 저지연 환경에 맞게 수정하고 재학습하여 성능을
비교하는 것이 목적이다.

## 2. 프로젝트의 모델 요구사항

이 프로젝트의 최종 목표는 Windows 노트북 환경에서 CPU와 GPU만 사용하여 음성
강화를 수행하고, 가능한 한 낮은 엔드투엔드 지연시간을 달성하는 것이다. 이를 위해
후속 모델은 다음 조건을 만족하거나 연구를 통해 만족시킬 가능성이 있어야 한다.

1. 미래 오디오 프레임을 요구하지 않는 causal 처리가 가능해야 한다.
2. batch size 1의 스트리밍 추론이 가능해야 한다.
3. 매 프레임의 계산량이 작고 처리시간 변동이 작아야 한다.
4. 모델 상태를 프레임 사이에 유지할 수 있어야 한다.
5. C++ 실시간 파이프라인에 배포할 수 있어야 한다.
6. RNNoise보다 나은 음성 품질을 목표로 할 수 있어야 한다.
7. 모델 구조, 프레임 크기, 정밀도 등을 변경하고 재학습할 수 있어야 한다.

모델의 평균 추론시간만 짧다고 위 조건을 만족하는 것은 아니다. 실제 지연시간은
다음 요소를 모두 포함한다.

```text
전체 지연시간
  = 입력 장치·드라이버 지연
  + 입력 프레임 대기시간
  + 모델 look-ahead
  + 모델 추론시간
  + 출력 버퍼·드라이버 지연
```

따라서 파라미터 수와 연산량뿐 아니라 window, hop, look-ahead, 스트리밍 상태 및
실제 배포 런타임을 함께 평가해야 한다.

## 3. GTCRN을 선정한 핵심 이유

### 3.1 매우 작은 파라미터 수와 연산량

GTCRN 공식 저장소가 공개한 현재 모델 규모는 약 **48.2K parameters**, 연산량은
약 **33.0 MMAC/s**이다. 이는 수백만 개의 파라미터를 사용하는 여러 음성 강화
모델보다 작기 때문에 다음과 같은 장점이 있다.

- 실시간 프레임 마감시간을 만족시킬 가능성이 높다.
- 모델 가중치와 중간 특징맵의 메모리 사용량이 작다.
- RTX 3060 6GB 환경에서 학습과 반복 실험을 수행하기에 부담이 적다.
- CPU, GPU, ONNX Runtime 등 여러 실행 환경을 비교하기 쉽다.
- 구조 변경, 양자화 및 pruning 전후를 반복 측정하기 좋다.

GTCRN 공식 저장소는 Intel i5-12400 CPU의 스트리밍 구현에서 약 `0.07`의 RTF도
보고한다. 다만 이 수치는 공식 실험 환경의 결과이므로 현재 노트북에서 동일하다고
가정하지 않고 직접 P50, P95, P99와 최대 처리시간을 측정해야 한다.

### 3.2 작은 모델로 RNNoise보다 높은 품질을 목표로 할 수 있음

RNNoise는 C API를 제공하고 48kHz 입력을 직접 처리하므로 시스템 통합 기준선으로
적합하다. 현재 프로젝트에서도 128-sample callback으로 120초 동안 안정적으로
실행됐으며, RNNoise 처리시간은 다음과 같았다.

| 항목 | 측정 결과 |
|---|---:|
| 평균 처리시간 | 0.333984ms |
| P99 처리시간 | 0.4449ms |
| 최대 처리시간 | 1.2706ms |
| PortAudio 및 FIFO 오류 | 0 |

따라서 RNNoise의 계산 성능과 시스템 안정성은 좋은 기준선이다. 그러나 RNNoise는
최신 모델과 비교할 때 음질 개선 능력에 한계가 있을 수 있다. GTCRN 공식 결과는
VCTK-DEMAND와 DNS3 평가에서 RNNoise보다 높은 성능을 보고한다. 즉 GTCRN은
RNNoise에 가까운 경량성을 추구하면서 더 나은 잡음 제거 품질을 연구할 수 있는
후보이다.

단, 논문 또는 공식 저장소의 점수만으로 현재 사용 환경에서 음질이 향상된다고
확정할 수 없다. 동일한 평가 음원과 동일한 조건에서 SI-SDR, STOI, PESQ 등의
객관적 지표와 청취 평가를 수행해야 한다.

### 3.3 스트리밍 구조와 공식 구현을 확인할 수 있음

GTCRN 공식 프로젝트에는 사전학습 모델과 스트리밍 관련 구현이 공개되어 있다.
따라서 논문만 존재하는 모델보다 다음 작업을 시작하기 쉽다.

- 원본 모델의 추론 결과 재현
- offline 추론과 streaming 추론의 출력 비교
- 프레임 간 recurrent state 유지 방식 분석
- ONNX 변환 및 C++ 런타임 연동
- CPU와 GPU의 batch 1 성능 비교
- 구조 변경 후 재학습 및 기존 모델과 비교

현재 RNNoise 파이프라인도 모델 처리 계층과 FIFO 프레임 계층을 분리하는 방향으로
설계되어 있으므로, 공통 `process(inputFrame, outputFrame)` 형태의 인터페이스를
도입하면 RNNoise와 GTCRN을 동일한 실행기와 측정 조건에서 비교할 수 있다.

### 3.4 모델 최적화 연구 주제가 명확함

GTCRN은 단순히 실행하는 데 그치지 않고 다음 최적화 과정을 연구 결과로 제시하기
좋다.

- STFT window와 hop 크기 축소
- 시간축 causal 처리와 zero-look-ahead 검증
- 스트리밍 state를 외부에 명시적으로 유지
- grouped 또는 depthwise 계열 연산 최적화
- FP32, FP16 및 INT8 정밀도 비교
- ONNX Runtime, CUDA, TensorRT 및 CPU 실행 비교
- CPU와 GPU 사이의 불필요한 메모리 복사 제거
- 16kHz 모델과 48kHz 모델 또는 리샘플링 경로 비교
- 음질 저하와 지연 감소 사이의 trade-off 측정

이는 모델 구조 최적화와 시스템 엔지니어링을 함께 다룬다는 프로젝트 목표에 잘
맞는다.

## 4. GTCRN 원본을 그대로 사용할 수 없는 이유

GTCRN이 작다는 사실과 10ms 이하의 알고리즘 지연을 갖는다는 것은 서로 다른
문제다. 공식 offline 추론 예제는 다음과 같은 조건을 사용한다.

| 설정 | 값 | 시간 환산 |
|---|---:|---:|
| sample rate | 16,000Hz | - |
| `n_fft` | 512 samples | 32ms |
| `hop_length` | 256 samples | 16ms |

hop 하나만 해도 16ms이므로 이 설정은 원본 그대로는 엄격한 10ms 이하 알고리즘
지연 목표에 맞지 않는다. 또한 현재 C++ 장치 파이프라인은 48kHz로 동작하므로
다음 중 하나를 결정해야 한다.

1. 48kHz 입력을 16kHz로 변환하고 출력에서 다시 48kHz로 변환한다.
2. GTCRN 프런트엔드와 모델을 48kHz용으로 수정하여 재학습한다.

첫 번째 방법은 기존 모델을 빠르게 검증하기 좋지만 리샘플링 비용과 지연이
추가된다. 두 번째 방법은 최종 시스템에는 더 적합할 수 있지만 학습 데이터,
연산량 및 모델 구조를 다시 검증해야 한다.

따라서 GTCRN은 다음 변경을 전제로 선정한 연구 후보이다.

- 10ms 목표에 맞는 더 짧은 window와 hop 설계
- 모든 시간축 연산의 causal 여부 확인
- 미래 프레임 look-ahead 제거
- 명시적인 streaming state 사용
- 구조 변경 후 재학습
- 변경 전후의 품질 및 실제 알고리즘 지연 측정

## 5. GPU 사용에 관한 판단

GTCRN은 매우 작은 모델이기 때문에 GPU가 반드시 CPU보다 빠르다고 볼 수 없다.
batch size 1의 짧은 프레임에서는 다음 비용이 실제 모델 계산보다 커질 수 있다.

- CPU에서 GPU로 입력을 전송하는 시간
- CUDA kernel launch 비용
- GPU 동기화 비용
- GPU에서 CPU로 결과를 가져오는 시간

따라서 구현 초기에는 PyTorch GPU 결과만 측정하지 않고 다음 경로를 같은 조건에서
비교한다.

| 실행 경로 | 측정 목적 |
|---|---|
| PyTorch CPU | 원본 모델의 CPU 기준 성능 |
| PyTorch CUDA | 학습 환경과 GPU 기준 성능 |
| ONNX Runtime CPU | C++ 배포 후보 성능 |
| ONNX Runtime CUDA | GPU 배포 및 전송 비용 포함 성능 |
| TensorRT | FP16/INT8 최적화 가능성 검증 |

평균 처리시간뿐 아니라 P99, 최대 처리시간과 callback deadline 초과 횟수를 기준으로
실제 배포 장치를 선택한다.

## 6. 다른 후보 모델과의 비교

GTCRN 외에도 실시간 음성 강화 모델은 존재한다. GTCRN을 선택했다는 것은 다른
모델이 나쁘다는 뜻이 아니라, 현재 프로젝트가 **초경량 구조의 수정과 저지연
스트리밍 최적화**를 우선하기 때문이다.

| 모델 | 주요 장점 | 현재 주 연구 모델로 먼저 선택하지 않은 이유 |
|---|---|---|
| RNNoise | C 기반, 48kHz, 매우 쉬운 실시간 통합 | 이미 시스템 기준선으로 통합됨. 480-sample 프레임과 음질 측면에서 최종 연구 모델로는 한계가 있음 |
| DeepFilterNet | 48kHz full-band 음성 강화와 실시간 구현 제공 | 고품질 비교 모델로 유용하지만 STFT와 모델 look-ahead를 포함한 지연을 따로 검증해야 하며 통합 범위가 더 큼 |
| DTLN | 1M 미만의 파라미터와 스트리밍 처리 구조 | 충분히 좋은 후보지만 GTCRN보다 모델 규모가 크며 overlap-add를 포함한 프레임 지연 검증이 필요함 |
| DCCRN | 복소 스펙트럼 처리와 높은 품질의 연구 기준 | 약 3.7M 파라미터로 GTCRN보다 무겁고 실시간 배포 구조가 복잡함 |
| Conv-TasNet | 시간 영역 처리로 STFT 의존성을 줄일 가능성 | 본래 음원 분리 중심이며 저지연 단일 채널 잡음 제거용 causal 구조로 수정·재학습해야 함 |

DeepFilterNet은 현재 파이프라인과 같은 48kHz full-band 모델이라는 점에서 향후
품질 중심 비교군으로 추가할 가치가 있다. 그러나 1차 연구 대상은 모델 크기가
작고 구조 변경 실험이 쉬운 GTCRN으로 유지한다.

## 7. RNNoise와 GTCRN의 역할 구분

두 모델의 역할은 다음과 같이 구분한다.

```text
RNNoise
  -> 현재 C++/WASAPI 파이프라인의 안정성 및 성능 기준선
  -> raw/framed/model 경로의 지연 분리 기준

GTCRN
  -> 저지연 causal 구조로 수정할 연구 대상
  -> RNNoise 대비 음질 향상 여부를 검증할 교체 후보

DeepFilterNet 등 다른 모델
  -> 필요할 경우 48kHz 또는 고음질 비교 기준으로 추가
```

RNNoise를 제거하고 바로 GTCRN으로 전환하지 않는다. GTCRN을 동일한 오디오 입력,
callback 크기, 실행시간과 측정 방식으로 검증한 뒤 RNNoise와 비교해야 한다.

## 8. GTCRN 최종 채택 조건

GTCRN은 다음 항목을 충족했을 때만 RNNoise의 최종 교체 모델로 판단한다.

### 기능 조건

- 프레임 간 state를 유지하는 streaming 추론이 정상 동작한다.
- offline 결과와 streaming 결과의 차이가 허용 범위 이내이다.
- 시간축에서 causal, zero-look-ahead 조건이 확인된다.
- C++ 파이프라인에서 지속적으로 처리할 수 있다.

### 지연 및 안정성 조건

- window, hop, look-ahead를 포함한 알고리즘 지연을 샘플 단위로 계산한다.
- P99 추론시간이 callback 시간 예산보다 충분히 작다.
- 최대 처리시간과 callback deadline 초과 횟수를 기록한다.
- 장시간 실행에서 PortAudio 및 내부 FIFO 오류가 발생하지 않는다.
- CPU-GPU 전송과 동기화를 포함한 전체 모델 경로 시간을 측정한다.

### 음질 조건

- RNNoise와 동일한 음원 및 잡음 조건으로 평가한다.
- SI-SDR, STOI, PESQ 등 객관적 지표를 기록한다.
- 무음, 정상 음성, 비정상 잡음 및 실제 생활 잡음을 포함한다.
- 객관적 지표와 함께 청취 평가를 수행한다.

### 전체 시스템 조건

- 장치 입출력 지연과 모델 알고리즘 지연을 분리해 기록한다.
- 물리적 loopback 측정으로 실제 엔드투엔드 지연을 확인한다.
- RNNoise보다 품질이 향상되고 안정성 및 지연 예산을 만족해야 한다.

## 9. 최종 선정 결론

GTCRN을 선정한 가장 큰 이유는 **RNNoise보다 높은 음질을 목표로 하면서도 매우 작은
파라미터 수와 연산량을 유지하고, 모델 구조를 causal streaming 방식으로 수정하는
연구가 가능하기 때문**이다.

다만 GTCRN 공식 모델의 16kHz, 32ms window, 16ms hop 설정은 현재 프로젝트의
10ms 이하 목표에 그대로 사용할 수 없다. 따라서 GTCRN 선정은 원본 모델의 즉시
통합을 의미하지 않으며, 다음 연구 절차를 전제로 한다.

```text
공식 GTCRN 재현
  -> offline/streaming 구조 및 알고리즘 지연 분석
  -> 짧은 window/hop과 causal state 구조 설계
  -> 재학습
  -> CPU/GPU/ONNX 성능 비교
  -> RNNoise와 동일 조건의 음질·지연·안정성 비교
  -> 최종 교체 여부 결정
```

현재 단계에서 RNNoise는 안정적인 시스템 기준선으로 유지하고, GTCRN은 저지연
모델 구조 최적화의 주 연구 대상으로 사용하는 것이 가장 적절하다.

## 10. 참고 자료

- [GTCRN 공식 저장소](https://github.com/Xiaobin-Rong/gtcrn)
- [GTCRN 공식 추론 코드](https://github.com/Xiaobin-Rong/gtcrn/blob/main/infer.py)
- [RNNoise 공식 저장소](https://github.com/xiph/rnnoise)
- [RNNoise 공식 C 예제](https://github.com/xiph/rnnoise/blob/main/examples/rnnoise_demo.c)
- [DeepFilterNet 공식 저장소](https://github.com/Rikorose/DeepFilterNet)
- [DeepFilterNet 논문](https://arxiv.org/abs/2110.05588)
- [DTLN 논문](https://arxiv.org/abs/2005.07551)
- [DCCRN 논문](https://arxiv.org/abs/2008.00264)
- [Conv-TasNet 논문](https://arxiv.org/abs/1809.07454)
