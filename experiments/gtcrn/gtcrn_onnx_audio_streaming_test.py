"""GTCRN ONNX 파형 단위 스트리밍 시뮬레이터.

이 스크립트는 WAV 전체의 STFT를 미리 계산했던 기존
``gtcrn_baseline_onnx_streaming_test.py``보다 한 단계 더 실제 오디오
파이프라인에 가깝게 동작한다.

처리 순서는 다음과 같다.

    256-sample 입력 블록
        -> 512-sample 입력 버퍼
        -> square-root Hann + RFFT
        -> GTCRN ONNX Runtime 추론
        -> IRFFT + square-root Hann
        -> overlap-add
        -> 256-sample 출력 블록

입력은 파일이지만 한 번에 전체 파형을 모델에 전달하지 않는다. 실제 오디오
콜백처럼 정확히 hop_length sample씩 순서대로 전달한다. 단, 아직 실시간
WASAPI 입출력, 48 kHz <-> 16 kHz resampling, callback scheduling은 포함하지
않는다.

현재 설정은 window=512 samples(32 ms), hop=256 samples(16 ms)이다. 첫 입력
블록 앞에 256개의 0을 붙이는 causal frame 정렬을 사용한다. 따라서 첫 실제
출력 블록은 다음 입력 블록을 받은 뒤 확정되며, 구조적으로 한 hop(16 ms)의
lookahead가 발생한다.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch


# -----------------------------------------------------------------------------
# 프로젝트 경로와 GTCRN ONNX 입출력 규격
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GTCRN_ROOT = PROJECT_ROOT / "third_party" / "gtcrn"
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "experiments"
    / "gtcrn"
    / "configs"
    / "onnx_streaming_baseline_16k.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gtcrn" / "results"

# GTCRN의 상태 캐시는 프레임 사이의 과거 정보를 보존한다. 매 프레임마다
# 0으로 초기화하면 모델이 시간 정보를 잃으므로, 한 음원을 처리하는 동안에는
# ONNX가 반환한 cache_out을 다음 프레임의 cache 입력으로 계속 전달해야 한다.
CONV_CACHE_SHAPE = (2, 1, 16, 16, 33)
TRA_CACHE_SHAPE = (2, 3, 1, 1, 16)
INTER_CACHE_SHAPE = (2, 1, 33, 16)

ONNX_OUTPUT_NAMES = (
    "enh",
    "conv_cache_out",
    "tra_cache_out",
    "inter_cache_out",
)

# overlap-add 정규화에서 0으로 나누는 것을 방지하기 위한 작은 값이다.
NORMALIZATION_EPSILON = np.float32(1.0e-8)


def parse_args() -> argparse.Namespace:
    """명령행 인자를 읽고 잘못된 측정 조건을 미리 차단한다."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a waveform-block GTCRN ONNX streaming simulation and measure "
            "the complete buffer/STFT/inference/ISTFT frame latency."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="ONNX streaming JSON configuration path.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=100,
        help="Untimed ONNX Runtime warm-up frame count.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=10,
        help="Measured passes over the complete input WAV.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="ONNX Runtime CPU intra-op thread count.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the enhanced WAV and metrics JSON.",
    )
    args = parser.parse_args()

    if args.warmup_frames < 0:
        parser.error("--warmup-frames must be zero or greater")
    if args.repetitions <= 0:
        parser.error("--repetitions must be greater than zero")
    if args.threads <= 0:
        parser.error("--threads must be greater than zero")
    return args


def resolve_project_path(value: str) -> Path:
    """설정 파일의 상대 경로를 프로젝트 루트 기준 절대 경로로 바꾼다."""

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config(path: Path) -> Dict[str, Any]:
    """JSON 설정을 읽고 이 테스트에 필요한 필드가 모두 있는지 확인한다."""

    resolved = path if path.is_absolute() else PROJECT_ROOT / path
    with resolved.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    required = {
        "name",
        "sample_rate",
        "n_fft",
        "win_length",
        "hop_length",
        "window",
        "center",
        "onnx_model",
        "input_audio",
        "max_spectral_error",
        "max_waveform_error",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")

    # 아래 구현은 50% overlap(window == 2 * hop)을 전제로 한다. 이 조건을
    # 명시적으로 검사해야 설정만 바뀐 채 잘못된 overlap-add가 실행되는 일을
    # 막을 수 있다.
    n_fft = int(config["n_fft"])
    win_length = int(config["win_length"])
    hop_length = int(config["hop_length"])
    if n_fft != 512:
        raise ValueError(
            "The official GTCRN ONNX model expects n_fft=512 (257 bins)"
        )
    if win_length != n_fft:
        raise ValueError("This test requires win_length == n_fft")
    if win_length != 2 * hop_length:
        raise ValueError("This test requires 50% overlap: win_length == 2 * hop")
    if str(config["window"]).lower() != "sqrt_hann":
        raise ValueError(f"Unsupported window: {config['window']}")
    return config


def build_sqrt_hann(length: int) -> np.ndarray:
    """PyTorch의 periodic Hann과 동일한 square-root Hann window를 만든다.

    ``np.hanning(length)``은 symmetric window이므로 ``torch.hann_window``의
    기본 periodic window와 마지막 sample이 다르다. 기존 GTCRN 기준선과
    정확히 같은 window를 얻기 위해 PyTorch로 생성한 뒤 NumPy로 변환한다.
    """

    return (
        torch.hann_window(length, periodic=True)
        .pow(0.5)
        .numpy()
        .astype(np.float32, copy=False)
    )


def create_caches() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """새 음원 처리를 시작할 때 사용할 0 상태 캐시를 생성한다."""

    return (
        np.zeros(CONV_CACHE_SHAPE, dtype=np.float32),
        np.zeros(TRA_CACHE_SHAPE, dtype=np.float32),
        np.zeros(INTER_CACHE_SHAPE, dtype=np.float32),
    )


def create_session(model_path: Path, threads: int) -> ort.InferenceSession:
    """GTCRN을 실행할 ONNX Runtime CPU 세션을 생성한다."""

    options = ort.SessionOptions()

    # 작은 모델을 한 프레임씩 실행하므로 여러 thread를 사용할 때 thread
    # scheduling 비용이 오히려 커질 수 있다. 기본 측정은 1 thread로 하되,
    # --threads 값으로 별도 비교할 수 있게 한다.
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def validate_onnx_contract(session: ort.InferenceSession) -> None:
    """ONNX 파일의 이름/shape/type이 코드의 가정과 같은지 검사한다.

    모델 파일이 다른 버전으로 교체되었는데 입출력 이름이나 shape가 달라진
    경우, 추론 도중 모호한 오류가 나는 대신 시작 시점에 명확히 실패시킨다.
    """

    expected_inputs = {
        "mix": (1, 257, 1, 2),
        "conv_cache": CONV_CACHE_SHAPE,
        "tra_cache": TRA_CACHE_SHAPE,
        "inter_cache": INTER_CACHE_SHAPE,
    }
    expected_outputs = {
        "enh": (1, 257, 1, 2),
        "conv_cache_out": CONV_CACHE_SHAPE,
        "tra_cache_out": TRA_CACHE_SHAPE,
        "inter_cache_out": INTER_CACHE_SHAPE,
    }

    actual_inputs = {node.name: node for node in session.get_inputs()}
    actual_outputs = {node.name: node for node in session.get_outputs()}
    if set(actual_inputs) != set(expected_inputs):
        raise RuntimeError(
            f"Unexpected ONNX inputs: {sorted(actual_inputs)}; "
            f"expected {sorted(expected_inputs)}"
        )
    if set(actual_outputs) != set(expected_outputs):
        raise RuntimeError(
            f"Unexpected ONNX outputs: {sorted(actual_outputs)}; "
            f"expected {sorted(expected_outputs)}"
        )

    for name, expected_shape in expected_inputs.items():
        node = actual_inputs[name]
        if tuple(node.shape) != expected_shape or node.type != "tensor(float)":
            raise RuntimeError(
                f"Unexpected input {name}: shape={node.shape}, type={node.type}; "
                f"expected shape={expected_shape}, type=tensor(float)"
            )
    for name, expected_shape in expected_outputs.items():
        node = actual_outputs[name]
        if tuple(node.shape) != expected_shape or node.type != "tensor(float)":
            raise RuntimeError(
                f"Unexpected output {name}: shape={node.shape}, type={node.type}; "
                f"expected shape={expected_shape}, type=tensor(float)"
            )


def run_onnx_frame(
    session: ort.InferenceSession,
    input_frame: np.ndarray,
    conv_cache: np.ndarray,
    tra_cache: np.ndarray,
    inter_cache: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """스펙트럼 한 프레임과 이전 상태를 ONNX에 넣고 새 상태를 반환한다."""

    outputs = session.run(
        list(ONNX_OUTPUT_NAMES),
        {
            "mix": np.ascontiguousarray(input_frame, dtype=np.float32),
            "conv_cache": conv_cache,
            "tra_cache": tra_cache,
            "inter_cache": inter_cache,
        },
    )
    return outputs[0], outputs[1], outputs[2], outputs[3]


def normalized_head(
    signal_buffer: np.ndarray,
    weight_buffer: np.ndarray,
    hop_length: int,
) -> np.ndarray:
    """overlap-add 버퍼의 확정된 앞쪽 한 hop을 정규화해 반환한다."""

    denominator = np.maximum(
        weight_buffer[:hop_length], NORMALIZATION_EPSILON
    )
    return (signal_buffer[:hop_length] / denominator).astype(
        np.float32, copy=True
    )


def shift_overlap_buffer(buffer: np.ndarray, hop_length: int) -> None:
    """출력한 한 hop을 제거하고 다음 frame이 더해질 공간을 만든다."""

    buffer[:-hop_length] = buffer[hop_length:]
    buffer[-hop_length:] = 0.0


class OnnxAudioStreamer:
    """한 번에 한 파형 블록을 처리하며 모든 스트리밍 상태를 보존한다."""

    def __init__(
        self,
        session: ort.InferenceSession,
        n_fft: int,
        hop_length: int,
        window: np.ndarray,
    ) -> None:
        self.session = session
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = window
        self.window_power = window * window
        self.reset()

    def reset(self) -> None:
        """새 음원을 처리하도록 오디오 버퍼와 모델 상태를 모두 초기화한다."""

        # input_buffer는 항상 최근 512 samples를 보존한다. 처음 앞쪽 절반은
        # 0이므로 첫 frame은 [0-padding 256 | 첫 입력 256]으로 구성된다.
        self.input_buffer = np.zeros(self.n_fft, dtype=np.float32)

        # synthesis frame은 서로 겹치므로 신호 합과 window 제곱의 합을 각각
        # 유지한다. weight로 나누어야 시작/끝 경계에서도 진폭이 복원된다.
        self.output_signal = np.zeros(self.n_fft, dtype=np.float32)
        self.output_weight = np.zeros(self.n_fft, dtype=np.float32)

        self.conv_cache, self.tra_cache, self.inter_cache = create_caches()
        self.frame_index = 0

    def process_chunk(
        self,
        input_chunk: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, Dict[str, float]]:
        """hop_length 크기의 파형 블록 하나를 처리한다.

        반환값:
        - output_chunk: 확정된 출력 블록. 첫 frame은 왼쪽 0-padding 영역에
          대응하므로 ``None``을 반환한다.
        - input_frame: 검증을 위해 사용한 ONNX 입력 스펙트럼.
        - timings: buffer/STFT/ONNX/ISTFT/전체 처리시간(ms).
        """

        if input_chunk.shape != (self.hop_length,):
            raise ValueError(
                f"Expected input chunk shape {(self.hop_length,)}, "
                f"got {input_chunk.shape}"
            )
        if input_chunk.dtype != np.float32:
            input_chunk = input_chunk.astype(np.float32)

        total_start = time.perf_counter_ns()

        # 1) 입력 버퍼 갱신: 오래된 256 samples를 버리고 새 블록을 뒤에 넣는다.
        section_start = time.perf_counter_ns()
        self.input_buffer[:-self.hop_length] = self.input_buffer[
            self.hop_length :
        ]
        self.input_buffer[-self.hop_length :] = input_chunk
        buffer_ms = (time.perf_counter_ns() - section_start) / 1_000_000.0

        # 2) Streaming STFT: 분석 window를 적용한 512 samples에 RFFT를 한다.
        #    실수 입력이므로 512-point FFT 결과 중 257개 bin만 사용한다.
        section_start = time.perf_counter_ns()
        windowed = self.input_buffer * self.window
        complex_spectrum = np.fft.rfft(windowed, n=self.n_fft)

        # ONNX는 complex tensor 대신 마지막 차원에 [real, imag]를 저장한다.
        input_frame = np.empty((1, self.n_fft // 2 + 1, 1, 2), dtype=np.float32)
        input_frame[0, :, 0, 0] = complex_spectrum.real
        input_frame[0, :, 0, 1] = complex_spectrum.imag
        stft_ms = (time.perf_counter_ns() - section_start) / 1_000_000.0

        # 3) GTCRN 추론: 반환된 세 cache를 다음 호출을 위해 그대로 저장한다.
        section_start = time.perf_counter_ns()
        (
            enhanced_frame,
            self.conv_cache,
            self.tra_cache,
            self.inter_cache,
        ) = run_onnx_frame(
            self.session,
            input_frame,
            self.conv_cache,
            self.tra_cache,
            self.inter_cache,
        )
        onnx_ms = (time.perf_counter_ns() - section_start) / 1_000_000.0

        # 4) Streaming ISTFT와 overlap-add.
        section_start = time.perf_counter_ns()
        enhanced_spectrum = (
            enhanced_frame[0, :, 0, 0].astype(np.float32)
            + 1j * enhanced_frame[0, :, 0, 1].astype(np.float32)
        )
        time_frame = np.fft.irfft(enhanced_spectrum, n=self.n_fft).astype(
            np.float32
        )

        # square-root Hann을 분석과 합성에 각각 한 번씩 적용하면 두 window의
        # 곱은 Hann이 된다. 50% overlap에서 인접 Hann의 합은 1이 된다.
        synthesis_frame = time_frame * self.window
        self.output_signal += synthesis_frame
        self.output_weight += self.window_power

        candidate_output = normalized_head(
            self.output_signal, self.output_weight, self.hop_length
        )
        shift_overlap_buffer(self.output_signal, self.hop_length)
        shift_overlap_buffer(self.output_weight, self.hop_length)

        # 첫 frame의 앞 절반은 실제 음원이 아니라 시작 0-padding에 해당한다.
        # 이 블록은 버리고, 두 번째 frame부터 실제 출력으로 취급한다.
        output_chunk = None if self.frame_index == 0 else candidate_output
        self.frame_index += 1
        istft_ms = (time.perf_counter_ns() - section_start) / 1_000_000.0
        total_ms = (time.perf_counter_ns() - total_start) / 1_000_000.0

        return output_chunk, input_frame, {
            "buffer_ms": buffer_ms,
            "stft_ms": stft_ms,
            "onnx_ms": onnx_ms,
            "istft_ms": istft_ms,
            "total_ms": total_ms,
        }

    def flush_tail(self) -> np.ndarray:
        """입력이 끝났을 때 overlap 버퍼에 남은 마지막 실제 블록을 꺼낸다.

        라이브 스트림에서는 다음 frame이 계속 들어오므로 자동으로 overlap이
        완성된다. 파일 끝에서는 다음 frame이 없으므로 현재 남은 window
        가중치만 이용해 마지막 블록을 정규화한다. 추가 ONNX 추론은 하지 않는다.
        """

        return normalized_head(
            self.output_signal, self.output_weight, self.hop_length
        )

    def caches_are_finite(self) -> bool:
        """모델 상태에 NaN 또는 Inf가 생기지 않았는지 확인한다."""

        return all(
            bool(np.isfinite(cache).all())
            for cache in (self.conv_cache, self.tra_cache, self.inter_cache)
        )


def pad_and_split_audio(
    audio: np.ndarray,
    hop_length: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """파형을 hop 단위로 0-padding하고 ``[blocks, hop]``으로 나눈다."""

    block_count = int(math.ceil(audio.size / float(hop_length)))
    padded_samples = block_count * hop_length
    pad_samples = padded_samples - int(audio.size)
    padded = np.pad(audio, (0, pad_samples)).astype(np.float32, copy=False)
    return padded, padded.reshape(block_count, hop_length), pad_samples


def torch_stft_reference(
    padded_audio: np.ndarray,
    window: np.ndarray,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """수동 ring-buffer STFT가 올바른지 확인할 batch 기준값을 만든다.

    수동 streamer는 첫 frame 앞에 한 hop의 0-padding을 둔다. 같은 파형을
    ``torch.stft(center=False)``에 넣어 두 결과를 비교하면, 실제 실시간
    처리와 무관한 FFT/framing 구현 오류를 발견할 수 있다.
    """

    left_padded = np.concatenate(
        [np.zeros(hop_length, dtype=np.float32), padded_audio]
    )
    with torch.inference_mode():
        reference_complex = torch.stft(
            torch.from_numpy(left_padded),
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=torch.from_numpy(window),
            center=False,
            return_complex=True,
        )
        reference = torch.view_as_real(reference_complex).unsqueeze(0)
    return reference.numpy().astype(np.float32, copy=False)


def identity_overlap_add(
    spectral_frames: np.ndarray,
    window: np.ndarray,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """모델을 우회해 STFT->ISTFT만 수행하고 원본 복원 정확도를 검사한다.

    이 함수가 원본을 복원하지 못하면 GTCRN이 아니라 window, frame 정렬 또는
    overlap-add 구현에 문제가 있다는 뜻이다.
    """

    output_signal = np.zeros(n_fft, dtype=np.float32)
    output_weight = np.zeros(n_fft, dtype=np.float32)
    window_power = window * window
    output_chunks: List[np.ndarray] = []

    for frame_index in range(spectral_frames.shape[2]):
        frame = spectral_frames[0, :, frame_index, :]
        complex_frame = frame[:, 0] + 1j * frame[:, 1]
        time_frame = np.fft.irfft(complex_frame, n=n_fft).astype(np.float32)
        output_signal += time_frame * window
        output_weight += window_power

        candidate = normalized_head(output_signal, output_weight, hop_length)
        shift_overlap_buffer(output_signal, hop_length)
        shift_overlap_buffer(output_weight, hop_length)

        # streamer와 동일하게 첫 0-padding 블록은 저장하지 않는다.
        if frame_index > 0:
            output_chunks.append(candidate)

    # 마지막 frame의 뒤쪽 절반은 파일 종료 시 flush해야 한다.
    output_chunks.append(normalized_head(output_signal, output_weight, hop_length))
    return np.concatenate(output_chunks).astype(np.float32, copy=False)


def percentile_summary(values_ms: Sequence[float]) -> Dict[str, float]:
    """평균과 tail latency를 함께 볼 수 있도록 백분위 통계를 계산한다."""

    values = np.asarray(values_ms, dtype=np.float64)
    if values.size == 0:
        raise ValueError("At least one timing sample is required")
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def rms(signal: np.ndarray) -> float:
    """overflow를 피하기 위해 float64로 RMS를 계산한다."""

    if signal.size == 0:
        return 0.0
    signal64 = signal.astype(np.float64, copy=False)
    return float(math.sqrt(float(np.mean(signal64 * signal64))))


def numpy_error(reference: np.ndarray, candidate: np.ndarray) -> Dict[str, float]:
    """두 배열의 최대/평균/RMS 오차와 상대 RMS 오차를 계산한다."""

    if reference.shape != candidate.shape:
        raise ValueError(
            f"Cannot compare shapes {reference.shape} and {candidate.shape}"
        )
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    absolute = np.abs(difference)
    reference_rms = rms(reference)
    error_rms = rms(difference)
    return {
        "max_abs": float(np.max(absolute)),
        "mean_abs": float(np.mean(absolute)),
        "rms": error_rms,
        "reference_rms": reference_rms,
        "relative_rms": error_rms / reference_rms if reference_rms > 0 else 0.0,
    }


def git_commit() -> str:
    """실험 재현을 위해 사용한 GTCRN submodule commit을 기록한다."""

    try:
        result = subprocess.run(
            ["git", "-C", str(GTCRN_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    onnx_model_path = resolve_project_path(str(config["onnx_model"]))
    input_path = resolve_project_path(str(config["input_audio"]))
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    ).resolve()

    if not onnx_model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_model_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input audio not found: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # soundfile은 float32 [-1, 1] 범위로 읽는다. 장치 입력이 stereo인 상황을
    # 미리 고려하여 2채널 이상이면 채널 평균으로 mono downmix한다.
    mix, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=False)
    input_channels = 1 if mix.ndim == 1 else int(mix.shape[1])
    if mix.ndim == 2:
        mix = np.mean(mix, axis=1, dtype=np.float32)
    if mix.ndim != 1:
        raise ValueError(f"Expected mono or interleaved audio, got shape {mix.shape}")
    if sample_rate != int(config["sample_rate"]):
        raise ValueError(
            f"Expected {config['sample_rate']} Hz input, got {sample_rate} Hz"
        )
    if mix.size == 0:
        raise ValueError("Input audio is empty")

    n_fft = int(config["n_fft"])
    hop_length = int(config["hop_length"])
    window = build_sqrt_hann(n_fft)
    padded_mix, input_chunks, end_padding_samples = pad_and_split_audio(
        np.ascontiguousarray(mix, dtype=np.float32), hop_length
    )

    session = create_session(onnx_model_path, args.threads)
    validate_onnx_contract(session)

    # ONNX Runtime은 첫 실행에서 graph 최적화와 내부 메모리 준비가 일어날 수
    # 있으므로 측정 전에 별도 상태로 warm-up한다. warm-up 캐시는 본 측정에
    # 절대 재사용하지 않는다.
    warmup_buffer = np.zeros(n_fft, dtype=np.float32)
    warmup_buffer[-hop_length:] = input_chunks[0]
    warmup_spectrum = np.fft.rfft(warmup_buffer * window, n=n_fft)
    warmup_frame = np.empty((1, n_fft // 2 + 1, 1, 2), dtype=np.float32)
    warmup_frame[0, :, 0, 0] = warmup_spectrum.real
    warmup_frame[0, :, 0, 1] = warmup_spectrum.imag
    conv_cache, tra_cache, inter_cache = create_caches()
    for _ in range(args.warmup_frames):
        _, conv_cache, tra_cache, inter_cache = run_onnx_frame(
            session,
            warmup_frame,
            conv_cache,
            tra_cache,
            inter_cache,
        )

    # 각 구간의 시간을 따로 모으면 모델 외에 STFT/ISTFT가 병목인지 확인할 수
    # 있다. total은 buffer 갱신부터 overlap-add까지의 전체 frame 처리시간이다.
    timing_samples: Dict[str, List[float]] = {
        "buffer": [],
        "stft": [],
        "onnx": [],
        "istft": [],
        "total": [],
    }
    first_pass_output_chunks: List[np.ndarray] = []
    first_pass_input_frames: List[np.ndarray] = []
    first_pass_cache_finite = False
    flush_times_ms: List[float] = []

    for repetition in range(args.repetitions):
        # 반복마다 완전히 새로운 스트림을 만들어 이전 음원의 모델 상태나
        # overlap 내용이 다음 측정에 섞이지 않게 한다.
        streamer = OnnxAudioStreamer(session, n_fft, hop_length, window)
        repetition_output_chunks: List[np.ndarray] = []

        for input_chunk in input_chunks:
            output_chunk, input_frame, frame_timing = streamer.process_chunk(
                input_chunk
            )
            for section in timing_samples:
                timing_samples[section].append(frame_timing[f"{section}_ms"])

            if output_chunk is not None:
                repetition_output_chunks.append(output_chunk)
            if repetition == 0:
                # 측정 구간 밖에서 copy하므로 결과 저장 비용은 frame latency에
                # 포함되지 않는다.
                first_pass_input_frames.append(input_frame.copy())

        flush_start = time.perf_counter_ns()
        repetition_output_chunks.append(streamer.flush_tail())
        flush_times_ms.append(
            (time.perf_counter_ns() - flush_start) / 1_000_000.0
        )

        if len(repetition_output_chunks) != input_chunks.shape[0]:
            raise RuntimeError(
                f"Expected {input_chunks.shape[0]} output chunks, got "
                f"{len(repetition_output_chunks)}"
            )

        if repetition == 0:
            first_pass_output_chunks = repetition_output_chunks
            first_pass_cache_finite = streamer.caches_are_finite()

    # 출력은 hop 배수까지 0-padding되어 있으므로 원래 입력 길이로 자른다.
    enhanced_padded = np.concatenate(first_pass_output_chunks).astype(
        np.float32, copy=False
    )
    enhanced = enhanced_padded[: mix.size]
    manual_spectra = np.concatenate(first_pass_input_frames, axis=2)

    # ------------------------------------------------------------------
    # Streaming frontend 자체의 정확성 검증
    # ------------------------------------------------------------------
    # 1) ring buffer로 만든 spectrum과 동일한 causal batch STFT를 비교한다.
    reference_spectra = torch_stft_reference(
        padded_mix, window, n_fft, hop_length
    )
    spectral_frontend_error = numpy_error(reference_spectra, manual_spectra)

    # 2) 모델을 우회한 STFT->ISTFT가 원본 파형을 복원하는지 확인한다.
    identity_padded = identity_overlap_add(
        manual_spectra, window, n_fft, hop_length
    )
    identity = identity_padded[: mix.size]
    identity_waveform_error = numpy_error(mix, identity)

    output_is_finite = bool(np.isfinite(enhanced).all())
    spectral_error_limit = float(config["max_spectral_error"])
    waveform_error_limit = float(config["max_waveform_error"])
    frontend_validation_passed = (
        spectral_frontend_error["max_abs"] <= spectral_error_limit
        and identity_waveform_error["max_abs"] <= waveform_error_limit
    )

    timing = {
        name: percentile_summary(samples)
        for name, samples in timing_samples.items()
    }
    hop_ms = hop_length / float(sample_rate) * 1000.0
    total_times = timing_samples["total"]
    deadline_misses = sum(value > hop_ms for value in total_times)
    deadline_passed = timing["total"]["p99_ms"] < hop_ms
    overall_passed = (
        output_is_finite
        and first_pass_cache_finite
        and frontend_validation_passed
        and deadline_passed
    )

    output_wav = output_dir / "streaming_onnx_audio_cpu_enhanced.wav"
    metrics_path = output_dir / "streaming_onnx_audio_cpu_metrics.json"
    sf.write(str(output_wav), enhanced, sample_rate, subtype="PCM_16")

    metrics: Dict[str, Any] = {
        "benchmark": {
            "name": "gtcrn_onnx_waveform_block_streaming",
            "kind": "causal_waveform_block_streaming_simulation",
            "runtime": "onnxruntime",
            "device": "cpu",
            "warmup_frames": args.warmup_frames,
            "repetitions": args.repetitions,
            "frames_per_pass": int(input_chunks.shape[0]),
            "measured_frames": len(total_times),
            "cpu_threads": args.threads,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pytorch_frontend_reference": torch.__version__,
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "active_providers": session.get_providers(),
            "gtcrn_commit": git_commit(),
        },
        "config": config,
        "frontend": {
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "win_length": n_fft,
            "hop_length": hop_length,
            "window": "periodic_sqrt_hann",
            "configured_center": bool(config["center"]),
            "effective_center": False,
            "start_padding": "one zero hop",
            "start_padding_samples": hop_length,
            "end_padding_samples": end_padding_samples,
            "structural_lookahead_samples": hop_length,
            "structural_lookahead_ms": hop_ms,
            "frame_input_shape": list(first_pass_input_frames[0].shape),
            "uses_streaming_stft": True,
            "uses_streaming_istft_overlap_add": True,
        },
        "model": {
            "path": str(onnx_model_path),
            "bytes": onnx_model_path.stat().st_size,
            "conv_cache_shape": list(CONV_CACHE_SHAPE),
            "tra_cache_shape": list(TRA_CACHE_SHAPE),
            "inter_cache_shape": list(INTER_CACHE_SHAPE),
            "cache_is_finite": first_pass_cache_finite,
        },
        "audio": {
            "input_path": str(input_path),
            "output_path": str(output_wav),
            "sample_rate": sample_rate,
            "input_channels": input_channels,
            "processing_channels": 1,
            "input_samples": int(mix.size),
            "padded_input_samples": int(padded_mix.size),
            "output_samples": int(enhanced.size),
            "duration_seconds": mix.size / float(sample_rate),
            "input_rms": rms(mix),
            "output_rms": rms(enhanced),
            "output_is_finite": output_is_finite,
        },
        "frontend_validation": {
            "streaming_vs_batch_causal_stft": spectral_frontend_error,
            "identity_stft_istft_waveform": identity_waveform_error,
            "max_spectral_error_allowed": spectral_error_limit,
            "max_waveform_error_allowed": waveform_error_limit,
            "passed": frontend_validation_passed,
        },
        "timing": {
            "measured_region": (
                "input buffer + NumPy RFFT + ONNX session.run + NumPy IRFFT/OLA"
            ),
            "buffer": timing["buffer"],
            "stft": timing["stft"],
            "onnx": timing["onnx"],
            "istft": timing["istft"],
            "total": timing["total"],
            "end_of_stream_flush": percentile_summary(flush_times_ms),
            "hop_budget_ms": hop_ms,
            "real_time_factor": timing["total"]["mean_ms"] / hop_ms,
            "deadline_miss_count": deadline_misses,
            "deadline_miss_rate": deadline_misses / len(total_times),
            "p99_deadline_passed": deadline_passed,
        },
        "result": {
            "passed": overall_passed,
            "note": (
                "File-driven causal waveform-block simulation. WASAPI, real-time "
                "pacing, 48/16 kHz resampling, and device latency are excluded."
            ),
        },
    }

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
        metrics_file.write("\n")

    print("[GTCRN ONNX audio streaming simulation]")
    print(f"Provider: {', '.join(session.get_providers())}")
    print(f"CPU threads: {args.threads}")
    print(
        f"Audio blocks per pass: {input_chunks.shape[0]} "
        f"x {hop_length} samples"
    )
    print(f"Measured frames: {len(total_times)}")
    print(
        "Frame mean (buffer/STFT/ONNX/ISTFT/total): "
        f"{timing['buffer']['mean_ms']:.4f}/"
        f"{timing['stft']['mean_ms']:.4f}/"
        f"{timing['onnx']['mean_ms']:.4f}/"
        f"{timing['istft']['mean_ms']:.4f}/"
        f"{timing['total']['mean_ms']:.4f} ms"
    )
    print(
        "Total frame P50/P95/P99/max: "
        f"{timing['total']['p50_ms']:.4f}/"
        f"{timing['total']['p95_ms']:.4f}/"
        f"{timing['total']['p99_ms']:.4f}/"
        f"{timing['total']['max_ms']:.4f} ms"
    )
    print(f"Hop budget: {hop_ms:.4f} ms")
    print(f"Total RTF: {metrics['timing']['real_time_factor']:.6f}")
    print(
        "Deadline misses: "
        f"{deadline_misses}/{len(total_times)} "
        f"({metrics['timing']['deadline_miss_rate'] * 100.0:.4f}%)"
    )
    print(
        "Streaming/batch causal STFT max/RMS error: "
        f"{spectral_frontend_error['max_abs']:.8g}/"
        f"{spectral_frontend_error['rms']:.8g}"
    )
    print(
        "Identity STFT/ISTFT waveform max/RMS error: "
        f"{identity_waveform_error['max_abs']:.8g}/"
        f"{identity_waveform_error['rms']:.8g}"
    )
    print(f"Enhanced WAV: {output_wav}")
    print(f"Metrics JSON: {metrics_path}")

    if deadline_misses > 0:
        print(
            "Warning: at least one complete audio frame exceeded the hop budget; "
            "inspect P99 and maximum latency before real-time integration."
        )

    # center=True 학습 설정과 causal frontend의 차이를 사용자가 놓치지 않도록
    # 실행할 때마다 명시적으로 알려준다.
    if bool(config["center"]):
        print(
            "Note: the config records center=true, but this real streaming "
            "frontend uses causal center=false with one zero hop at startup."
        )

    if overall_passed:
        print("GTCRN ONNX audio streaming simulation passed.")
        return 0

    print("GTCRN ONNX audio streaming simulation failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"Error: {exception}", file=sys.stderr)
        raise SystemExit(1)
