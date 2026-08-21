"""Official GTCRN offline baseline benchmark.

This script intentionally imports the unmodified model implementation from
third_party/gtcrn.  Experiment outputs are written outside the submodule so the
official source and checkpoints remain unchanged.

The benchmark measures offline whole-utterance STFT, model, and ISTFT times.
It does not represent per-frame streaming latency; that requires a separate
stateful streaming benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GTCRN_ROOT = PROJECT_ROOT / "third_party" / "gtcrn"
DEFAULT_CONFIG = (
    PROJECT_ROOT / "experiments" / "gtcrn" / "configs" / "baseline_16k.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gtcrn" / "results"

# Import the official implementation without copying or editing the submodule.
# Disabling bytecode generation prevents __pycache__ from dirtying the submodule.
sys.dont_write_bytecode = True
if str(GTCRN_ROOT) not in sys.path:
    sys.path.insert(0, str(GTCRN_ROOT))

from gtcrn import GTCRN  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the official GTCRN offline baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Baseline JSON configuration path.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="PyTorch execution device.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Untimed whole-pipeline warm-up runs.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Number of measured whole-pipeline runs.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op threads; 0 keeps the PyTorch default.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for enhanced WAV and metrics JSON files.",
    )
    args = parser.parse_args()

    if args.warmup < 0:
        parser.error("--warmup must be zero or greater")
    if args.runs <= 0:
        parser.error("--runs must be greater than zero")
    if args.threads < 0:
        parser.error("--threads must be zero or greater")
    return args


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config(path: Path) -> Dict[str, Any]:
    resolved = path if path.is_absolute() else (PROJECT_ROOT / path)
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
        "checkpoint",
        "input_audio",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")
    return config


def build_window(config: Dict[str, Any], device: torch.device) -> torch.Tensor:
    window_name = str(config["window"]).lower()
    win_length = int(config["win_length"])
    if window_name != "sqrt_hann":
        raise ValueError(f"Unsupported window: {config['window']}")
    return torch.hann_window(win_length, device=device).pow(0.5)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_call(
    function: Callable[[], torch.Tensor], device: torch.device
) -> Tuple[torch.Tensor, float]:
    synchronize(device)
    start = time.perf_counter_ns()
    result = function()
    synchronize(device)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
    return result, elapsed_ms


def percentile_summary(values_ms: List[float]) -> Dict[str, float]:
    values = np.asarray(values_ms, dtype=np.float64)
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


def gtcrn_commit() -> str:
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


def make_stft(
    audio: torch.Tensor, window: torch.Tensor, config: Dict[str, Any]
) -> torch.Tensor:
    complex_spectrum = torch.stft(
        audio,
        n_fft=int(config["n_fft"]),
        hop_length=int(config["hop_length"]),
        win_length=int(config["win_length"]),
        window=window,
        center=bool(config["center"]),
        return_complex=True,
    )
    # GTCRN expects the official (frequency, time, real/imaginary) layout.
    return torch.view_as_real(complex_spectrum)


def make_istft(
    spectrum: torch.Tensor,
    window: torch.Tensor,
    config: Dict[str, Any],
    output_length: int,
) -> torch.Tensor:
    # Supplying length avoids the shortened output produced by the official
    # example when torch.istft infers its own output length.
    complex_spectrum = torch.view_as_complex(spectrum.contiguous())
    return torch.istft(
        complex_spectrum,
        n_fft=int(config["n_fft"]),
        hop_length=int(config["hop_length"]),
        win_length=int(config["win_length"]),
        window=window,
        center=bool(config["center"]),
        length=output_length,
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")

    device = torch.device(args.device)
    checkpoint_path = resolve_project_path(str(config["checkpoint"]))
    input_path = resolve_project_path(str(config["input_audio"]))
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    ).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input audio not found: {input_path}")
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

    model = GTCRN()
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if "model" not in checkpoint:
        raise KeyError("Checkpoint does not contain a 'model' state dictionary")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    audio = torch.from_numpy(np.ascontiguousarray(mix)).to(device)
    window = build_window(config, device)
    output_length = int(audio.numel())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for _ in range(args.warmup):
            warmup_spectrum = make_stft(audio, window, config)
            warmup_output = model(warmup_spectrum.unsqueeze(0))[0]
            make_istft(warmup_output, window, config, output_length)
        synchronize(device)

        stft_times: List[float] = []
        model_times: List[float] = []
        istft_times: List[float] = []
        total_times: List[float] = []
        enhanced = torch.empty_like(audio)

        for _ in range(args.runs):
            spectrum, stft_ms = measure_call(
                lambda: make_stft(audio, window, config), device
            )
            model_output, model_ms = measure_call(
                lambda: model(spectrum.unsqueeze(0))[0], device
            )
            enhanced, istft_ms = measure_call(
                lambda: make_istft(
                    model_output, window, config, output_length
                ),
                device,
            )

            stft_times.append(stft_ms)
            model_times.append(model_ms)
            istft_times.append(istft_ms)
            total_times.append(stft_ms + model_ms + istft_ms)

    enhanced_np = enhanced.detach().cpu().numpy().astype(np.float32, copy=False)
    if enhanced_np.shape != mix.shape:
        raise RuntimeError(
            f"Output shape {enhanced_np.shape} does not match input shape {mix.shape}"
        )
    if not np.isfinite(enhanced_np).all():
        raise RuntimeError("GTCRN output contains NaN or infinite values")

    device_label = "cuda" if device.type == "cuda" else "cpu"
    output_wav = output_dir / f"baseline_offline_{device_label}_enhanced.wav"
    metrics_path = output_dir / f"baseline_offline_{device_label}_metrics.json"
    sf.write(str(output_wav), enhanced_np, sample_rate, subtype="PCM_16")

    total_summary = percentile_summary(total_times)
    duration_seconds = len(mix) / float(sample_rate)
    metrics: Dict[str, Any] = {
        "benchmark": {
            "name": config["name"],
            "kind": "offline_whole_utterance",
            "warmup_runs": args.warmup,
            "measured_runs": args.runs,
            "device": str(device),
            "cpu_threads": torch.get_num_threads(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gtcrn_commit": gtcrn_commit(),
        },
        "config": config,
        "model": {
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "checkpoint_bytes": checkpoint_path.stat().st_size,
        },
        "audio": {
            "input_path": str(input_path),
            "output_path": str(output_wav),
            "sample_rate": sample_rate,
            "input_channels": input_channels,
            "processing_channels": 1,
            "input_samples": int(mix.size),
            "output_samples": int(enhanced_np.size),
            "duration_seconds": duration_seconds,
            "input_rms": rms(mix),
            "output_rms": rms(enhanced_np),
            "output_is_finite": bool(np.isfinite(enhanced_np).all()),
        },
        "timing": {
            "stft": percentile_summary(stft_times),
            "model": percentile_summary(model_times),
            "istft": percentile_summary(istft_times),
            "total": total_summary,
            "real_time_factor": total_summary["mean_ms"]
            / (duration_seconds * 1000.0),
        },
        "memory": {
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            )
        },
        "limitations": [
            "This is whole-utterance offline timing, not streaming frame latency.",
            "File decoding and output WAV encoding are excluded from timing.",
            "Objective quality metrics require a matching clean reference signal.",
        ],
    }

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
        metrics_file.write("\n")

    print("[GTCRN offline baseline]")
    print(f"Device: {device}")
    print(f"Input: {input_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Audio: {sample_rate} Hz, {mix.size} samples, {duration_seconds:.3f} s")
    print(
        f"Parameters: total={total_parameters:,}, "
        f"trainable={trainable_parameters:,}"
    )
    print(
        "STFT mean/P99: "
        f"{metrics['timing']['stft']['mean_ms']:.3f}/"
        f"{metrics['timing']['stft']['p99_ms']:.3f} ms"
    )
    print(
        "Model mean/P99: "
        f"{metrics['timing']['model']['mean_ms']:.3f}/"
        f"{metrics['timing']['model']['p99_ms']:.3f} ms"
    )
    print(
        "ISTFT mean/P99: "
        f"{metrics['timing']['istft']['mean_ms']:.3f}/"
        f"{metrics['timing']['istft']['p99_ms']:.3f} ms"
    )
    print(
        "Total mean/P99/max: "
        f"{metrics['timing']['total']['mean_ms']:.3f}/"
        f"{metrics['timing']['total']['p99_ms']:.3f}/"
        f"{metrics['timing']['total']['max_ms']:.3f} ms"
    )
    print(f"RTF: {metrics['timing']['real_time_factor']:.6f}")
    print(f"Input/output RMS: {metrics['audio']['input_rms']:.6f}/"
          f"{metrics['audio']['output_rms']:.6f}")
    print(f"Enhanced WAV: {output_wav}")
    print(f"Metrics JSON: {metrics_path}")
    print("GTCRN offline baseline passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"Error: {exception}", file=sys.stderr)
        raise SystemExit(1)
