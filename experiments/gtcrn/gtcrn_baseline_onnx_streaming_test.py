"""GTCRN ONNX Runtime model-state streaming baseline test.

The test intentionally uses the same WAV, STFT settings, spectral frame shape,
and cache-reset policy as ``gtcrn_baseline_streaming_test.py``. A PyTorch
StreamGTCRN pass is used as the numerical reference, while only ONNX Runtime
``session.run`` calls are included in the latency statistics.

This is not yet a complete real-time audio pipeline: the complete STFT is
calculated before inference, and streaming STFT/ISTFT, resampling, WASAPI, and
audio-device latency are outside the measured region.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STREAM_ROOT = PROJECT_ROOT / "third_party" / "gtcrn" / "stream"
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "experiments"
    / "gtcrn"
    / "configs"
    / "onnx_streaming_baseline_16k.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gtcrn" / "results"

CONV_CACHE_SHAPE = (2, 1, 16, 16, 33)
TRA_CACHE_SHAPE = (2, 3, 1, 1, 16)
INTER_CACHE_SHAPE = (2, 1, 33, 16)
INPUT_NAMES = ("mix", "conv_cache", "tra_cache", "inter_cache")
OUTPUT_NAMES = (
    "enh",
    "conv_cache_out",
    "tra_cache_out",
    "inter_cache_out",
)

# Import the official GTCRN streaming implementation without modifying the
# vendored submodule or creating __pycache__ files inside it.
sys.dont_write_bytecode = True
if str(STREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(STREAM_ROOT))

from gtcrn import GTCRN  # noqa: E402
from gtcrn_stream import StreamGTCRN  # noqa: E402
from modules.convert import convert_to_stream  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate GTCRN ONNX model-state streaming against PyTorch and "
            "measure ONNX Runtime CPU frame latency."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="ONNX streaming baseline JSON configuration path.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=100,
        help="Untimed ONNX Runtime warm-up iterations.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=10,
        help="Measured passes over all input spectral frames.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU intra-op threads used by ONNX Runtime and PyTorch reference.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for enhanced WAV and metrics JSON files.",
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
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config(path: Path) -> Dict[str, Any]:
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
        "checkpoint",
        "input_audio",
        "max_spectral_error",
        "max_waveform_error",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")
    return config


def build_window(config: Dict[str, Any]) -> torch.Tensor:
    if str(config["window"]).lower() != "sqrt_hann":
        raise ValueError(f"Unsupported window: {config['window']}")
    return torch.hann_window(int(config["win_length"])).pow(0.5)


def create_numpy_caches() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A new utterance must start with zero state. The returned states are then
    # carried from one spectral frame to the next.
    return (
        np.zeros(CONV_CACHE_SHAPE, dtype=np.float32),
        np.zeros(TRA_CACHE_SHAPE, dtype=np.float32),
        np.zeros(INTER_CACHE_SHAPE, dtype=np.float32),
    )


def create_torch_caches() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(CONV_CACHE_SHAPE),
        torch.zeros(TRA_CACHE_SHAPE),
        torch.zeros(INTER_CACHE_SHAPE),
    )


def percentile_summary(values_ms: Sequence[float]) -> Dict[str, float]:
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
    if signal.size == 0:
        return 0.0
    signal64 = signal.astype(np.float64, copy=False)
    return float(math.sqrt(float(np.mean(signal64 * signal64))))


def numpy_error(reference: np.ndarray, candidate: np.ndarray) -> Dict[str, float]:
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
    try:
        result = subprocess.run(
            ["git", "-C", str(STREAM_ROOT.parent), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def create_session(model_path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def node_shape(node: ort.NodeArg) -> Tuple[Any, ...]:
    return tuple(node.shape)


def validate_onnx_contract(session: ort.InferenceSession) -> None:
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
            f"Unexpected ONNX inputs: {sorted(actual_inputs)}, "
            f"expected {sorted(expected_inputs)}"
        )
    if set(actual_outputs) != set(expected_outputs):
        raise RuntimeError(
            f"Unexpected ONNX outputs: {sorted(actual_outputs)}, "
            f"expected {sorted(expected_outputs)}"
        )

    for name, expected_shape in expected_inputs.items():
        node = actual_inputs[name]
        if node_shape(node) != expected_shape or node.type != "tensor(float)":
            raise RuntimeError(
                f"Unexpected input {name}: shape={node.shape}, type={node.type}; "
                f"expected shape={expected_shape}, type=tensor(float)"
            )
    for name, expected_shape in expected_outputs.items():
        node = actual_outputs[name]
        if node_shape(node) != expected_shape or node.type != "tensor(float)":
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
    outputs = session.run(
        list(OUTPUT_NAMES),
        {
            "mix": np.ascontiguousarray(input_frame, dtype=np.float32),
            "conv_cache": conv_cache,
            "tra_cache": tra_cache,
            "inter_cache": inter_cache,
        },
    )
    return outputs[0], outputs[1], outputs[2], outputs[3]


def pytorch_streaming_reference(
    spectrum: torch.Tensor,
    checkpoint_path: Path,
) -> Tuple[torch.Tensor, int, int]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if "model" not in checkpoint:
        raise KeyError("Checkpoint does not contain a 'model' state dictionary")

    offline_model = GTCRN().eval()
    offline_model.load_state_dict(checkpoint["model"])
    stream_model = StreamGTCRN().eval()
    convert_to_stream(stream_model, offline_model)

    outputs: List[torch.Tensor] = []
    conv_cache, tra_cache, inter_cache = create_torch_caches()
    with torch.inference_mode():
        for frame_index in range(spectrum.shape[2]):
            frame = spectrum[:, :, frame_index : frame_index + 1, :]
            output, conv_cache, tra_cache, inter_cache = stream_model(
                frame, conv_cache, tra_cache, inter_cache
            )
            outputs.append(output.detach().clone())

    return (
        torch.cat(outputs, dim=2),
        sum(parameter.numel() for parameter in offline_model.parameters()),
        sum(parameter.numel() for parameter in stream_model.parameters()),
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    torch.set_num_threads(args.threads)

    onnx_model_path = resolve_project_path(str(config["onnx_model"]))
    checkpoint_path = resolve_project_path(str(config["checkpoint"]))
    input_path = resolve_project_path(str(config["input_audio"]))
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    ).resolve()

    for label, path in (
        ("ONNX model", onnx_model_path),
        ("checkpoint", checkpoint_path),
        ("input audio", input_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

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

    audio = torch.from_numpy(np.ascontiguousarray(mix))
    window = build_window(config)
    with torch.inference_mode():
        complex_spectrum = torch.stft(
            audio,
            n_fft=int(config["n_fft"]),
            hop_length=int(config["hop_length"]),
            win_length=int(config["win_length"]),
            window=window,
            center=bool(config["center"]),
            return_complex=True,
        )
        spectrum = torch.view_as_real(complex_spectrum).unsqueeze(0).contiguous()

    expected_frame_shape = (1, int(config["n_fft"]) // 2 + 1, 1, 2)
    first_frame = spectrum[:, :, 0:1, :]
    if tuple(first_frame.shape) != expected_frame_shape:
        raise RuntimeError(
            f"Unexpected frame shape {tuple(first_frame.shape)}, "
            f"expected {expected_frame_shape}"
        )

    # Build the same official streaming model used by the PyTorch benchmark.
    # This reference pass is deliberately outside the ONNX timing region.
    pytorch_output, offline_parameters, stream_parameters = (
        pytorch_streaming_reference(spectrum, checkpoint_path)
    )

    session = create_session(onnx_model_path, args.threads)
    validate_onnx_contract(session)
    spectrum_np = spectrum.numpy().astype(np.float32, copy=False)

    # Warm-up has independent state so its history cannot leak into a measured
    # pass. This also lets ONNX Runtime finish graph and memory initialization.
    conv_cache, tra_cache, inter_cache = create_numpy_caches()
    warmup_frame = spectrum_np[:, :, 0:1, :]
    for _ in range(args.warmup_frames):
        _, conv_cache, tra_cache, inter_cache = run_onnx_frame(
            session,
            warmup_frame,
            conv_cache,
            tra_cache,
            inter_cache,
        )

    frame_times_ms: List[float] = []
    first_pass_outputs: List[np.ndarray] = []
    final_caches: Tuple[np.ndarray, np.ndarray, np.ndarray]

    for repetition in range(args.repetitions):
        # Every repetition represents a new utterance and therefore starts
        # from zero state. Within the repetition, returned caches are reused.
        conv_cache, tra_cache, inter_cache = create_numpy_caches()

        for frame_index in range(spectrum_np.shape[2]):
            input_frame = spectrum_np[:, :, frame_index : frame_index + 1, :]
            start_ns = time.perf_counter_ns()
            output_frame, conv_cache, tra_cache, inter_cache = run_onnx_frame(
                session,
                input_frame,
                conv_cache,
                tra_cache,
                inter_cache,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            frame_times_ms.append(elapsed_ms)

            if repetition == 0:
                first_pass_outputs.append(output_frame.copy())

        final_caches = (conv_cache, tra_cache, inter_cache)

    onnx_output = np.concatenate(first_pass_outputs, axis=2)
    pytorch_output_np = pytorch_output.numpy().astype(np.float32, copy=False)
    if onnx_output.shape != pytorch_output_np.shape:
        raise RuntimeError(
            f"ONNX output shape {onnx_output.shape} does not match PyTorch "
            f"shape {pytorch_output_np.shape}"
        )

    spectral_error = numpy_error(pytorch_output_np, onnx_output)
    output_is_finite = bool(np.isfinite(onnx_output).all())
    cache_is_finite = all(bool(np.isfinite(cache).all()) for cache in final_caches)

    onnx_spectrum = torch.from_numpy(onnx_output[0]).contiguous()
    pytorch_spectrum = pytorch_output[0].contiguous()
    with torch.inference_mode():
        enhanced = torch.istft(
            torch.view_as_complex(onnx_spectrum),
            n_fft=int(config["n_fft"]),
            hop_length=int(config["hop_length"]),
            win_length=int(config["win_length"]),
            window=window,
            center=bool(config["center"]),
            length=int(audio.numel()),
        )
        pytorch_enhanced = torch.istft(
            torch.view_as_complex(pytorch_spectrum),
            n_fft=int(config["n_fft"]),
            hop_length=int(config["hop_length"]),
            win_length=int(config["win_length"]),
            window=window,
            center=bool(config["center"]),
            length=int(audio.numel()),
        )

    enhanced_np = enhanced.numpy().astype(np.float32, copy=False)
    pytorch_enhanced_np = pytorch_enhanced.numpy().astype(np.float32, copy=False)
    if enhanced_np.shape != mix.shape:
        raise RuntimeError(
            f"Output shape {enhanced_np.shape} does not match input {mix.shape}"
        )
    waveform_error = numpy_error(pytorch_enhanced_np, enhanced_np)
    output_is_finite = output_is_finite and bool(np.isfinite(enhanced_np).all())

    timing = percentile_summary(frame_times_ms)
    hop_ms = int(config["hop_length"]) / float(sample_rate) * 1000.0
    deadline_misses = sum(value > hop_ms for value in frame_times_ms)
    deadline_passed = timing["p99_ms"] < hop_ms
    spectral_error_limit = float(config["max_spectral_error"])
    waveform_error_limit = float(config["max_waveform_error"])
    equivalence_passed = (
        spectral_error["max_abs"] <= spectral_error_limit
        and waveform_error["max_abs"] <= waveform_error_limit
    )
    overall_passed = (
        output_is_finite
        and cache_is_finite
        and equivalence_passed
        and deadline_passed
    )

    output_wav = output_dir / "streaming_onnx_cpu_enhanced.wav"
    metrics_path = output_dir / "streaming_onnx_cpu_metrics.json"
    sf.write(str(output_wav), enhanced_np, sample_rate, subtype="PCM_16")

    input_metadata = {node.name: node for node in session.get_inputs()}
    output_metadata = {node.name: node for node in session.get_outputs()}
    metrics: Dict[str, Any] = {
        "benchmark": {
            "name": config["name"],
            "kind": "spectral_frame_model_streaming",
            "runtime": "onnxruntime",
            "device": "cpu",
            "warmup_frames": args.warmup_frames,
            "repetitions": args.repetitions,
            "measured_frames": len(frame_times_ms),
            "cpu_threads": args.threads,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pytorch_reference": torch.__version__,
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "active_providers": session.get_providers(),
            "gtcrn_commit": git_commit(),
        },
        "config": config,
        "model": {
            "onnx_model_bytes": onnx_model_path.stat().st_size,
            "checkpoint_bytes": checkpoint_path.stat().st_size,
            "offline_parameters": offline_parameters,
            "stream_parameters": stream_parameters,
            "input_frame_shape": list(first_frame.shape),
            "output_frame_shape": list(first_pass_outputs[0].shape),
            "spectrum_frames_per_pass": int(spectrum_np.shape[2]),
            "inputs": {
                name: {
                    "shape": list(input_metadata[name].shape),
                    "type": input_metadata[name].type,
                }
                for name in INPUT_NAMES
            },
            "outputs": {
                name: {
                    "shape": list(output_metadata[name].shape),
                    "type": output_metadata[name].type,
                }
                for name in OUTPUT_NAMES
            },
        },
        "caches": {
            "conv_shape": list(final_caches[0].shape),
            "tra_shape": list(final_caches[1].shape),
            "inter_shape": list(final_caches[2].shape),
            "all_finite": cache_is_finite,
            "reset_at_each_repetition": True,
        },
        "audio": {
            "input_path": str(input_path),
            "output_path": str(output_wav),
            "sample_rate": sample_rate,
            "input_channels": input_channels,
            "processing_channels": 1,
            "input_samples": int(mix.size),
            "output_samples": int(enhanced_np.size),
            "duration_seconds": len(mix) / float(sample_rate),
            "input_rms": rms(mix),
            "output_rms": rms(enhanced_np),
            "output_is_finite": output_is_finite,
        },
        "equivalence": {
            "reference": "PyTorch StreamGTCRN using the same checkpoint",
            "spectral": spectral_error,
            "waveform": waveform_error,
            "max_spectral_error_allowed": spectral_error_limit,
            "max_waveform_error_allowed": waveform_error_limit,
            "passed": equivalence_passed,
        },
        "timing": {
            "measured_region": "onnxruntime.InferenceSession.run only",
            "model_frame": timing,
            "hop_budget_ms": hop_ms,
            "real_time_factor": timing["mean_ms"] / hop_ms,
            "deadline_miss_count": deadline_misses,
            "deadline_miss_rate": deadline_misses / len(frame_times_ms),
            "p99_deadline_passed": deadline_passed,
        },
        "result": {
            "passed": overall_passed,
            "note": (
                "Model-state streaming only; streaming STFT/ISTFT, resampling, "
                "and audio I/O are excluded."
            ),
        },
    }

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
        metrics_file.write("\n")

    print("[GTCRN ONNX Runtime streaming baseline]")
    print(f"Provider: {', '.join(session.get_providers())}")
    print(f"CPU threads: {args.threads}")
    print(f"Audio frames per pass: {spectrum_np.shape[2]}")
    print(f"Measured frames: {len(frame_times_ms)}")
    print(
        f"Input/output frame shape: {tuple(first_frame.shape)}/"
        f"{tuple(first_pass_outputs[0].shape)}"
    )
    print(
        "Cache shapes: "
        f"conv={tuple(final_caches[0].shape)}, "
        f"tra={tuple(final_caches[1].shape)}, "
        f"inter={tuple(final_caches[2].shape)}"
    )
    print(
        "Model frame mean/P50/P95/P99/max: "
        f"{timing['mean_ms']:.4f}/{timing['p50_ms']:.4f}/"
        f"{timing['p95_ms']:.4f}/{timing['p99_ms']:.4f}/"
        f"{timing['max_ms']:.4f} ms"
    )
    print(f"Hop budget: {hop_ms:.4f} ms")
    print(f"RTF: {metrics['timing']['real_time_factor']:.6f}")
    print(
        "Deadline misses: "
        f"{deadline_misses}/{len(frame_times_ms)} "
        f"({metrics['timing']['deadline_miss_rate'] * 100.0:.4f}%)"
    )
    print(
        "PyTorch/ONNX spectral max/mean/RMS error: "
        f"{spectral_error['max_abs']:.8g}/"
        f"{spectral_error['mean_abs']:.8g}/"
        f"{spectral_error['rms']:.8g}"
    )
    print(
        "PyTorch/ONNX waveform max/RMS error: "
        f"{waveform_error['max_abs']:.8g}/{waveform_error['rms']:.8g}"
    )
    print(f"Enhanced WAV: {output_wav}")
    print(f"Metrics JSON: {metrics_path}")

    if deadline_misses > 0:
        print(
            "Warning: at least one frame exceeded the hop budget; inspect P99 "
            "and maximum latency before real-time integration."
        )

    if overall_passed:
        print("GTCRN ONNX Runtime streaming baseline passed.")
        return 0

    print("GTCRN ONNX Runtime streaming baseline failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"Error: {exception}", file=sys.stderr)
        raise SystemExit(1)
