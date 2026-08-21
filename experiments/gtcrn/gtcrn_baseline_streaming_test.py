"""Official GTCRN PyTorch streaming-model baseline test.

The input WAV is transformed to a complete STFT first. The model then receives
exactly one spectral frame at a time while its convolution, attention, and GRU
caches are carried between frames. This validates model-state streaming and
measures model-only frame latency. It does not yet measure a causal streaming
STFT/ISTFT frontend, resampling, or audio-device latency.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STREAM_ROOT = PROJECT_ROOT / "third_party" / "gtcrn" / "stream"
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "experiments"
    / "gtcrn"
    / "configs"
    / "streaming_baseline_16k.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gtcrn" / "results"

CONV_CACHE_SHAPE = (2, 1, 16, 16, 33)
TRA_CACHE_SHAPE = (2, 3, 1, 1, 16)
INTER_CACHE_SHAPE = (2, 1, 33, 16)

# Keep the official submodule unchanged while importing its streaming modules.
sys.dont_write_bytecode = True
if str(STREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(STREAM_ROOT))

from gtcrn import GTCRN  # noqa: E402
from gtcrn_stream import StreamGTCRN  # noqa: E402
from modules.convert import convert_to_stream  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and benchmark official GTCRN model streaming."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Streaming baseline JSON configuration path.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="PyTorch execution device.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=100,
        help="Untimed single-frame warm-up iterations.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=10,
        help="Measured passes over the input spectrum.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op threads; zero keeps the PyTorch default.",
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
    if args.threads < 0:
        parser.error("--threads must be zero or greater")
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
        "checkpoint",
        "input_audio",
        "max_spectral_error_cpu",
        "max_spectral_error_cuda",
        "max_waveform_error",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")
    return config


def build_window(config: Dict[str, Any], device: torch.device) -> torch.Tensor:
    if str(config["window"]).lower() != "sqrt_hann":
        raise ValueError(f"Unsupported window: {config['window']}")
    return torch.hann_window(
        int(config["win_length"]), device=device
    ).pow(0.5)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def create_caches(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(CONV_CACHE_SHAPE, device=device),
        torch.zeros(TRA_CACHE_SHAPE, device=device),
        torch.zeros(INTER_CACHE_SHAPE, device=device),
    )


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


def tensor_error(reference: torch.Tensor, candidate: torch.Tensor) -> Dict[str, float]:
    difference = (reference - candidate).detach().float()
    absolute = difference.abs()
    reference_rms = torch.sqrt(torch.mean(reference.detach().float() ** 2))
    error_rms = torch.sqrt(torch.mean(difference * difference))
    return {
        "max_abs": float(absolute.max().item()),
        "mean_abs": float(absolute.mean().item()),
        "rms": float(error_rms.item()),
        "reference_rms": float(reference_rms.item()),
        "relative_rms": float(
            (error_rms / reference_rms).item() if reference_rms.item() > 0 else 0.0
        ),
    }


def all_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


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

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if "model" not in checkpoint:
        raise KeyError("Checkpoint does not contain a 'model' state dictionary")

    offline_model = GTCRN().to(device).eval()
    offline_model.load_state_dict(checkpoint["model"])
    stream_model = StreamGTCRN().to(device).eval()
    convert_to_stream(stream_model, offline_model)

    offline_parameters = sum(p.numel() for p in offline_model.parameters())
    stream_parameters = sum(p.numel() for p in stream_model.parameters())
    audio = torch.from_numpy(np.ascontiguousarray(mix)).to(device)
    window = build_window(config, device)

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
        spectrum = torch.view_as_real(complex_spectrum).unsqueeze(0)
        offline_output = offline_model(spectrum)[0]

        expected_input_shape = (
            1,
            int(config["n_fft"]) // 2 + 1,
            1,
            2,
        )
        first_frame = spectrum[:, :, 0:1, :]
        if tuple(first_frame.shape) != expected_input_shape:
            raise RuntimeError(
                f"Unexpected frame shape {tuple(first_frame.shape)}, "
                f"expected {expected_input_shape}"
            )

        # Warm-up uses separate state. Real measurement always starts from zero
        # caches so warm-up history cannot leak into the measured output.
        conv_cache, tra_cache, inter_cache = create_caches(device)
        for _ in range(args.warmup_frames):
            _, conv_cache, tra_cache, inter_cache = stream_model(
                first_frame, conv_cache, tra_cache, inter_cache
            )
        synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        frame_times_ms: List[float] = []
        first_pass_outputs: List[torch.Tensor] = []
        final_caches: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]

        for repetition in range(args.repetitions):
            conv_cache, tra_cache, inter_cache = create_caches(device)

            for frame_index in range(spectrum.shape[2]):
                input_frame = spectrum[:, :, frame_index : frame_index + 1, :]
                synchronize(device)
                start = time.perf_counter_ns()
                (
                    output_frame,
                    conv_cache,
                    tra_cache,
                    inter_cache,
                ) = stream_model(
                    input_frame, conv_cache, tra_cache, inter_cache
                )
                synchronize(device)
                elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                frame_times_ms.append(elapsed_ms)

                if repetition == 0:
                    first_pass_outputs.append(output_frame.detach().clone())

            final_caches = (conv_cache, tra_cache, inter_cache)

        stream_output = torch.cat(first_pass_outputs, dim=2)[0]

        if stream_output.shape != offline_output.shape:
            raise RuntimeError(
                f"Streaming output shape {tuple(stream_output.shape)} does not "
                f"match offline shape {tuple(offline_output.shape)}"
            )

        stream_complex = torch.view_as_complex(stream_output.contiguous())
        offline_complex = torch.view_as_complex(offline_output.contiguous())
        output_length = int(audio.numel())
        enhanced = torch.istft(
            stream_complex,
            n_fft=int(config["n_fft"]),
            hop_length=int(config["hop_length"]),
            win_length=int(config["win_length"]),
            window=window,
            center=bool(config["center"]),
            length=output_length,
        )
        offline_enhanced = torch.istft(
            offline_complex,
            n_fft=int(config["n_fft"]),
            hop_length=int(config["hop_length"]),
            win_length=int(config["win_length"]),
            window=window,
            center=bool(config["center"]),
            length=output_length,
        )

    spectral_error = tensor_error(offline_output, stream_output)
    waveform_error = tensor_error(offline_enhanced, enhanced)
    cache_is_finite = all(all_finite(cache) for cache in final_caches)
    output_is_finite = all_finite(stream_output) and all_finite(enhanced)

    enhanced_np = enhanced.detach().cpu().numpy().astype(np.float32, copy=False)
    if enhanced_np.shape != mix.shape:
        raise RuntimeError(
            f"Output shape {enhanced_np.shape} does not match input shape {mix.shape}"
        )

    timing = percentile_summary(frame_times_ms)
    hop_ms = int(config["hop_length"]) / float(sample_rate) * 1000.0
    deadline_misses = sum(value > hop_ms for value in frame_times_ms)
    deadline_passed = timing["p99_ms"] < hop_ms
    spectral_error_limit = float(
        config[
            "max_spectral_error_cuda"
            if device.type == "cuda"
            else "max_spectral_error_cpu"
        ]
    )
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

    device_label = "cuda" if device.type == "cuda" else "cpu"
    output_wav = output_dir / f"streaming_pytorch_{device_label}_enhanced.wav"
    metrics_path = output_dir / f"streaming_pytorch_{device_label}_metrics.json"
    sf.write(str(output_wav), enhanced_np, sample_rate, subtype="PCM_16")

    metrics: Dict[str, Any] = {
        "benchmark": {
            "name": config["name"],
            "kind": "spectral_frame_model_streaming",
            "device": str(device),
            "warmup_frames": args.warmup_frames,
            "repetitions": args.repetitions,
            "measured_frames": len(frame_times_ms),
            "cpu_threads": torch.get_num_threads(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gtcrn_commit": git_commit(),
        },
        "config": config,
        "model": {
            "offline_parameters": offline_parameters,
            "stream_parameters": stream_parameters,
            "checkpoint_bytes": checkpoint_path.stat().st_size,
            "input_frame_shape": list(first_frame.shape),
            "output_frame_shape": list(first_pass_outputs[0].shape),
            "spectrum_frames_per_pass": int(spectrum.shape[2]),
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
            "spectral": spectral_error,
            "waveform": waveform_error,
            "max_spectral_error_allowed": spectral_error_limit,
            "max_waveform_error_allowed": waveform_error_limit,
            "passed": equivalence_passed,
        },
        "timing": {
            "model_frame": timing,
            "hop_budget_ms": hop_ms,
            "real_time_factor": timing["mean_ms"] / hop_ms,
            "deadline_miss_count": deadline_misses,
            "deadline_miss_rate": deadline_misses / len(frame_times_ms),
            "p99_deadline_passed": deadline_passed,
        },
        "memory": {
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            )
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

    print("[GTCRN PyTorch streaming baseline]")
    print(f"Device: {device}")
    print(f"Audio frames per pass: {spectrum.shape[2]}")
    print(f"Measured frames: {len(frame_times_ms)}")
    print(f"Input/output frame shape: {tuple(first_frame.shape)}/"
          f"{tuple(first_pass_outputs[0].shape)}")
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
        "Offline/stream spectral max/mean/RMS error: "
        f"{spectral_error['max_abs']:.8g}/"
        f"{spectral_error['mean_abs']:.8g}/"
        f"{spectral_error['rms']:.8g}"
    )
    print(
        "Offline/stream waveform max/RMS error: "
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
        print("GTCRN PyTorch streaming baseline passed.")
        return 0

    print("GTCRN PyTorch streaming baseline failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"Error: {exception}", file=sys.stderr)
        raise SystemExit(1)
