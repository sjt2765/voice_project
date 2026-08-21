"""GTCRN ONNX 실시간 pacing 및 producer-worker 안정성 테스트.

실제 WASAPI 장치를 열지는 않지만, 오디오 callback이 16 ms마다 입력 블록을
전달하는 상황을 시간축까지 포함해 시뮬레이션한다.

    Main thread (가상 audio callback)
        절대 시각 기준 16 ms 주기로 입력 생성
        -> bounded input queue

    Worker thread
        queue 대기 -> Streaming STFT -> ONNX -> ISTFT/overlap-add
        -> bounded output queue

    Main thread (가상 playback callback)
        정해진 playback tick에서 출력 소비

기존 ``gtcrn_onnx_audio_streaming_test.py``는 파일을 가능한 빠르게 처리하지만,
이 파일은 각 hop의 실제 시간이 될 때까지 기다린다. ``sleep(0.016)``을 반복하지
않고 최초 시작 시각에서 각 절대 deadline을 계산하므로 sleep 오차가 다음
frame으로 누적되지 않는다.

이 결과는 Python thread/queue 환경의 사전 안정성 지표다. 실제 WASAPI 장치
buffer, driver scheduling, 48/16 kHz resampling 및 물리적 왕복 지연은 포함하지
않으므로 최종 hard real-time 보장을 의미하지 않는다.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import argparse
import json
import math
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort
import soundfile as sf

# 검증이 끝난 STFT -> ONNX -> ISTFT 구현은 중복 작성하지 않고 재사용한다.
# 두 파일이 같은 디렉터리에 있으므로 스크립트 직접 실행 시 import할 수 있다.
from gtcrn_onnx_audio_streaming_test import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    OnnxAudioStreamer,
    PROJECT_ROOT,
    build_sqrt_hann,
    create_session,
    git_commit,
    load_config,
    pad_and_split_audio,
    percentile_summary,
    resolve_project_path,
    validate_onnx_contract,
)


# Queue에는 InputPacket과 종료 표식이 함께 들어간다. 유일한 object instance를
# 사용하면 정상 데이터와 종료 요청을 확실하게 구분할 수 있다.
STOP_TOKEN = object()


@dataclass(frozen=True)
class InputPacket:
    """가상 capture callback이 worker에게 전달하는 입력 한 블록."""

    sequence: int
    scheduled_ns: int
    arrival_ns: int
    audio: np.ndarray


@dataclass(frozen=True)
class OutputPacket:
    """Worker가 가상 playback callback에 전달하는 출력 한 블록."""

    output_sequence: int
    produced_by_input_sequence: int
    ready_ns: int
    audio: np.ndarray


@dataclass
class WorkerStatistics:
    """Worker thread만 기록하는 통계.

    하나의 thread만 값을 추가하므로 frame마다 별도 lock을 잡지 않는다.
    Main thread는 worker.join() 이후에 이 값을 읽는다.
    """

    processed_frames: int = 0
    emitted_output_frames: int = 0
    output_queue_overflow: int = 0
    non_finite_output_frames: int = 0
    sequence_gap_count: int = 0
    deadline_miss_count: int = 0
    cache_is_finite: bool = False
    flush_ms: Optional[float] = None
    exception: Optional[str] = None
    queue_wait_ms: List[float] = field(default_factory=list)
    completion_from_schedule_ms: List[float] = field(default_factory=list)
    deadline_lateness_ms: List[float] = field(default_factory=list)
    buffer_ms: List[float] = field(default_factory=list)
    stft_ms: List[float] = field(default_factory=list)
    onnx_ms: List[float] = field(default_factory=list)
    istft_ms: List[float] = field(default_factory=list)
    processing_total_ms: List[float] = field(default_factory=list)
    input_queue_depth_after_get: List[int] = field(default_factory=list)


@dataclass
class CallbackStatistics:
    """Main thread의 가상 capture/playback callback 통계."""

    attempted_input_frames: int = 0
    enqueued_input_frames: int = 0
    input_queue_overflow: int = 0
    playback_expected_frames: int = 0
    playback_consumed_frames: int = 0
    playback_underflow: int = 0
    stale_output_frames: int = 0
    duplicate_output_frames: int = 0
    callback_period_miss_count: int = 0
    callback_jitter_ms: List[float] = field(default_factory=list)
    callback_interval_error_ms: List[float] = field(default_factory=list)
    enqueue_ms: List[float] = field(default_factory=list)
    input_queue_depth_after_put: List[int] = field(default_factory=list)
    playback_ready_margin_ms: List[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    """실시간 pacing 테스트용 명령행 인자를 정의한다."""

    parser = argparse.ArgumentParser(
        description="Run a real-time-paced GTCRN ONNX producer/worker test."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="ONNX streaming JSON configuration path.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=600.0,
        help="Requested real-time test duration in seconds.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=100,
        help="Untimed full-pipeline warm-up frame count.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="ONNX Runtime CPU intra-op thread count.",
    )
    parser.add_argument(
        "--queue-capacity",
        type=int,
        default=4,
        help="Maximum input and output queue size.",
    )
    parser.add_argument(
        "--start-delay-ms",
        type=float,
        default=100.0,
        help="Delay before the first callback, allowing worker startup.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the timestamped metrics JSON.",
    )
    args = parser.parse_args()

    if args.seconds <= 0:
        parser.error("--seconds must be greater than zero")
    if args.warmup_frames < 0:
        parser.error("--warmup-frames must be zero or greater")
    if args.threads <= 0:
        parser.error("--threads must be greater than zero")
    if args.queue_capacity <= 0:
        parser.error("--queue-capacity must be greater than zero")
    if args.start_delay_ms < 0:
        parser.error("--start-delay-ms must be zero or greater")
    return args

class WindowsHighResolutionTimer:
    """Windows 고해상도 Waitable Timer를 관리한다."""

    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002

    TIMER_MODIFY_STATE = 0x0002
    SYNCHRONIZE = 0x00100000
    TIMER_ACCESS = TIMER_MODIFY_STATE | SYNCHRONIZE

    INFINITE = 0xFFFFFFFF
    WAIT_OBJECT_0 = 0x00000000
    WAIT_FAILED = 0xFFFFFFFF

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "WindowsHighResolutionTimer requires Windows"
            )

        self.kernel32 = ctypes.WinDLL(
            "kernel32",
            use_last_error=True,
        )

        # Win32 함수 인자와 반환형을 명시한다.
        self.kernel32.CreateWaitableTimerExW.argtypes = [
            ctypes.c_void_p,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self.kernel32.CreateWaitableTimerExW.restype = (
            wintypes.HANDLE
        )

        self.kernel32.SetWaitableTimer.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_longlong),
            wintypes.LONG,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.BOOL,
        ]
        self.kernel32.SetWaitableTimer.restype = (
            wintypes.BOOL
        )

        self.kernel32.WaitForSingleObject.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        self.kernel32.WaitForSingleObject.restype = (
            wintypes.DWORD
        )

        self.kernel32.CloseHandle.argtypes = [
            wintypes.HANDLE,
        ]
        self.kernel32.CloseHandle.restype = wintypes.BOOL

        # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION은
        # Windows 10 1803 이상에서 지원된다.
        self.handle = (
            self.kernel32.CreateWaitableTimerExW(
                None,
                None,
                self.CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                self.TIMER_ACCESS,
            )
        )

        if not self.handle:
            raise ctypes.WinError(
                ctypes.get_last_error()
            )

    def wait_until_ns(self, target_ns: int) -> int:
        """perf_counter_ns 기준 절대 target까지 대기한다."""

        while True:
            now_ns = time.perf_counter_ns()
            remaining_ns = target_ns - now_ns

            if remaining_ns <= 0:
                return now_ns

            # SetWaitableTimer의 시간 단위는 100ns이다.
            # 올림 계산을 사용해 target보다 일찍 깨는 것을 방지한다.
            remaining_100ns = max(
                1,
                (remaining_ns + 99) // 100,
            )

            # 음수는 현재 시점부터의 상대시간을 의미한다.
            due_time = ctypes.c_longlong(
                -remaining_100ns
            )

            succeeded = (
                self.kernel32.SetWaitableTimer(
                    self.handle,
                    ctypes.byref(due_time),
                    0,       # 0이면 one-shot timer
                    None,    # APC callback 사용 안 함
                    None,
                    False,   # 절전 상태 해제 안 함
                )
            )

            if not succeeded:
                raise ctypes.WinError(
                    ctypes.get_last_error()
                )

            wait_result = (
                self.kernel32.WaitForSingleObject(
                    self.handle,
                    self.INFINITE,
                )
            )

            if wait_result == self.WAIT_FAILED:
                raise ctypes.WinError(
                    ctypes.get_last_error()
                )

            if wait_result != self.WAIT_OBJECT_0:
                raise RuntimeError(
                    "Unexpected WaitForSingleObject result: "
                    f"0x{wait_result:08X}"
                )

            # Timer가 깨어난 후에도 target에 도달했는지 다시 확인한다.
            # 하드웨어나 OS 특성 때문에 조금 일찍 깨어날 가능성에 대비한다.

    def close(self) -> None:
        """Windows timer handle을 해제한다."""

        if self.handle:
            if not self.kernel32.CloseHandle(self.handle):
                raise ctypes.WinError(ctypes.get_last_error())

            self.handle = None

    def __enter__(self, ) -> "WindowsHighResolutionTimer":
        return self

    def __exit__(self, exception_type, exception_value, traceback_object,) -> None:
        self.close()

def wait_until_ns(
    target_ns: int,
    timer: WindowsHighResolutionTimer,
) -> int:
    """고해상도 Windows timer로 절대 target까지 대기한다."""

    return timer.wait_until_ns(target_ns)


def signed_summary(values_ms: Sequence[float]) -> Dict[str, float]:
    """음수도 의미가 있는 margin/lateness 값의 통계를 계산한다."""

    values = np.asarray(values_ms, dtype=np.float64)
    if values.size == 0:
        return {
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
    }


def safe_percentile_summary(values_ms: Sequence[float]) -> Dict[str, float]:
    """측정값이 없어도 결과 JSON 구조가 유지되도록 통계를 반환한다."""

    if not values_ms:
        return {
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return percentile_summary(values_ms)


def offer_output_packet(
    output_queue: queue.Queue,
    packet: OutputPacket,
    stats: WorkerStatistics,
) -> None:
    """Worker를 막지 않도록 non-blocking으로 출력 packet을 전달한다."""

    if not bool(np.isfinite(packet.audio).all()):
        stats.non_finite_output_frames += 1

    try:
        output_queue.put_nowait(packet)
        stats.emitted_output_frames += 1
    except queue.Full:
        # 실제 시스템의 render FIFO overflow에 해당한다. 여기서 worker가
        # 기다리면 다음 입력 deadline까지 연쇄적으로 놓칠 수 있으므로 drop한다.
        stats.output_queue_overflow += 1


def worker_main(
    input_queue: queue.Queue,
    output_queue: queue.Queue,
    session: ort.InferenceSession,
    n_fft: int,
    hop_length: int,
    window: np.ndarray,
    period_ns: int,
    stats: WorkerStatistics,
) -> None:
    """입력 queue를 소비하며 GTCRN 파이프라인을 실행하는 worker."""

    streamer = OnnxAudioStreamer(session, n_fft, hop_length, window)
    previous_input_sequence: Optional[int] = None
    last_received_sequence: Optional[int] = None

    try:
        while True:
            item = input_queue.get()
            try:
                if item is STOP_TOKEN:
                    break
                if not isinstance(item, InputPacket):
                    raise TypeError(f"Unexpected input item: {type(item)}")

                packet = item
                processing_start_ns = time.perf_counter_ns()
                stats.queue_wait_ms.append(
                    (processing_start_ns - packet.arrival_ns) / 1_000_000.0
                )
                stats.input_queue_depth_after_get.append(input_queue.qsize())

                if (
                    last_received_sequence is not None
                    and packet.sequence != last_received_sequence + 1
                ):
                    stats.sequence_gap_count += 1
                last_received_sequence = packet.sequence

                output_chunk, _, frame_timing = streamer.process_chunk(packet.audio)
                processing_end_ns = time.perf_counter_ns()

                stats.processed_frames += 1
                stats.buffer_ms.append(frame_timing["buffer_ms"])
                stats.stft_ms.append(frame_timing["stft_ms"])
                stats.onnx_ms.append(frame_timing["onnx_ms"])
                stats.istft_ms.append(frame_timing["istft_ms"])
                stats.processing_total_ms.append(frame_timing["total_ms"])
                stats.completion_from_schedule_ms.append(
                    (processing_end_ns - packet.scheduled_ns) / 1_000_000.0
                )

                # 입력 i의 처리는 다음 callback 전에 끝나야 한다. 양수 값은
                # 원래 예정된 deadline을 넘긴 실제 miss다.
                deadline_ns = packet.scheduled_ns + period_ns
                lateness_ms = (
                    processing_end_ns - deadline_ns
                ) / 1_000_000.0
                stats.deadline_lateness_ms.append(lateness_ms)
                if lateness_ms > 0.0:
                    stats.deadline_miss_count += 1

                # Causal WOLA에서 frame i의 출력은 바로 이전 입력 block에
                # 해당한다. 첫 frame은 시작 padding이므로 출력이 없다.
                if output_chunk is not None:
                    if previous_input_sequence is None:
                        raise RuntimeError("Output exists without previous input")
                    offer_output_packet(
                        output_queue,
                        OutputPacket(
                            output_sequence=previous_input_sequence,
                            produced_by_input_sequence=packet.sequence,
                            ready_ns=processing_end_ns,
                            audio=output_chunk,
                        ),
                        stats,
                    )
                previous_input_sequence = packet.sequence
            finally:
                input_queue.task_done()

        # 테스트 종료 시 overlap buffer에 남은 마지막 실제 block을 flush한다.
        if previous_input_sequence is not None:
            flush_start_ns = time.perf_counter_ns()
            tail = streamer.flush_tail()
            ready_ns = time.perf_counter_ns()
            stats.flush_ms = (ready_ns - flush_start_ns) / 1_000_000.0
            offer_output_packet(
                output_queue,
                OutputPacket(
                    output_sequence=previous_input_sequence,
                    produced_by_input_sequence=previous_input_sequence,
                    ready_ns=ready_ns,
                    audio=tail,
                ),
                stats,
            )

        stats.cache_is_finite = streamer.caches_are_finite()
    except Exception:
        # Worker 예외를 조용히 삼키면 underflow만 보여 원인을 찾기 어렵다.
        stats.exception = traceback.format_exc()


def drain_output_queue(
    output_queue: queue.Queue,
    pending_outputs: Dict[int, OutputPacket],
    callback_stats: CallbackStatistics,
) -> None:
    """준비된 모든 출력을 sequence별 pending map으로 옮긴다."""

    while True:
        try:
            item = output_queue.get_nowait()
        except queue.Empty:
            return

        try:
            if not isinstance(item, OutputPacket):
                raise TypeError(f"Unexpected output item: {type(item)}")
            if item.output_sequence in pending_outputs:
                callback_stats.duplicate_output_frames += 1
            else:
                pending_outputs[item.output_sequence] = item
        finally:
            output_queue.task_done()


def consume_playback_output(
    tick_index: int,
    start_ns: int,
    period_ns: int,
    output_queue: queue.Queue,
    pending_outputs: Dict[int, OutputPacket],
    callback_stats: CallbackStatistics,
) -> None:
    """가상 playback callback이 현재 tick에 필요한 출력을 소비한다.

    입력 j는 다음 frame j+1이 들어와야 overlap이 완성되므로 callback 구조에서
    j+2 tick에 재생한다. 예를 들어 tick 2에서는 output sequence 0이 필요하다.
    """

    drain_output_queue(output_queue, pending_outputs, callback_stats)
    expected_sequence = tick_index - 2
    if expected_sequence < 0:
        return

    callback_stats.playback_expected_frames += 1

    # 이미 지난 playback deadline의 출력은 현재 block을 대신할 수 없다.
    stale_sequences = [
        sequence for sequence in pending_outputs if sequence < expected_sequence
    ]
    for sequence in stale_sequences:
        del pending_outputs[sequence]
        callback_stats.stale_output_frames += 1

    packet = pending_outputs.pop(expected_sequence, None)
    if packet is None:
        callback_stats.playback_underflow += 1
        return

    callback_stats.playback_consumed_frames += 1
    playback_deadline_ns = start_ns + tick_index * period_ns
    callback_stats.playback_ready_margin_ms.append(
        (playback_deadline_ns - packet.ready_ns) / 1_000_000.0
    )


def enqueue_stop_token(
    input_queue: queue.Queue,
    worker: threading.Thread,
) -> bool:
    """Queue가 잠시 가득 차도 worker를 막지 않으며 종료 표식을 전달한다."""

    while worker.is_alive():
        try:
            input_queue.put(STOP_TOKEN, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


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

    mix, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=False)
    input_channels = 1 if mix.ndim == 1 else int(mix.shape[1])
    if mix.ndim == 2:
        mix = np.mean(mix, axis=1, dtype=np.float32)
    if mix.ndim != 1 or mix.size == 0:
        raise ValueError(f"Expected non-empty mono audio, got shape {mix.shape}")
    if sample_rate != int(config["sample_rate"]):
        raise ValueError(
            f"Expected {config['sample_rate']} Hz input, got {sample_rate} Hz"
        )

    n_fft = int(config["n_fft"])
    hop_length = int(config["hop_length"])
    period_seconds = hop_length / float(sample_rate)
    period_ns = int(round(period_seconds * 1_000_000_000.0))
    period_ms = period_ns / 1_000_000.0
    scheduled_frames = max(1, int(math.ceil(args.seconds / period_seconds)))

    window = build_sqrt_hann(n_fft)
    _, source_chunks, _ = pad_and_split_audio(
        np.ascontiguousarray(mix, dtype=np.float32), hop_length
    )
    session = create_session(onnx_model_path, args.threads)
    validate_onnx_contract(session)

    # 실제 측정과 동일한 전체 경로를 별도 상태에서 warm-up한다.
    warmup_streamer = OnnxAudioStreamer(session, n_fft, hop_length, window)
    for frame_index in range(args.warmup_frames):
        warmup_streamer.process_chunk(
            source_chunks[frame_index % source_chunks.shape[0]]
        )

    input_queue: queue.Queue = queue.Queue(maxsize=args.queue_capacity)
    output_queue: queue.Queue = queue.Queue(maxsize=args.queue_capacity)
    worker_stats = WorkerStatistics()
    callback_stats = CallbackStatistics()
    pending_outputs: Dict[int, OutputPacket] = {}

    worker = threading.Thread(
        target=worker_main,
        name="gtcrn-onnx-worker",
        args=(
            input_queue,
            output_queue,
            session,
            n_fft,
            hop_length,
            window,
            period_ns,
            worker_stats,
        ),
        daemon=False,
    )

    pacing_timer = WindowsHighResolutionTimer()

    worker.start()

    # 모든 target은 start + index * period로 계산하여 drift를 방지한다.
    start_ns = time.perf_counter_ns() + int(args.start_delay_ms * 1_000_000.0)
    previous_callback_ns: Optional[int] = None
    attempted_frames = 0
    interrupted = False

    try:
        for frame_index in range(scheduled_frames):
            if not worker.is_alive():
                break

            scheduled_ns = start_ns + frame_index * period_ns
            callback_ns = wait_until_ns(scheduled_ns, pacing_timer)
            attempted_frames += 1
            callback_stats.attempted_input_frames += 1

            jitter_ms = (callback_ns - scheduled_ns) / 1_000_000.0
            callback_stats.callback_jitter_ms.append(jitter_ms)
            if callback_ns - scheduled_ns > period_ns:
                callback_stats.callback_period_miss_count += 1

            if previous_callback_ns is not None:
                callback_stats.callback_interval_error_ms.append(
                    ((callback_ns - previous_callback_ns) - period_ns)
                    / 1_000_000.0
                )
            previous_callback_ns = callback_ns

            # Duplex callback처럼 현재 출력 확인 후 새 capture 입력을 전달한다.
            consume_playback_output(
                frame_index,
                start_ns,
                period_ns,
                output_queue,
                pending_outputs,
                callback_stats,
            )

            packet = InputPacket(
                sequence=frame_index,
                scheduled_ns=scheduled_ns,
                arrival_ns=callback_ns,
                audio=source_chunks[frame_index % source_chunks.shape[0]],
            )
            enqueue_start_ns = time.perf_counter_ns()
            try:
                input_queue.put_nowait(packet)
                callback_stats.enqueued_input_frames += 1
                callback_stats.input_queue_depth_after_put.append(
                    input_queue.qsize()
                )
            except queue.Full:
                # Callback은 queue 공간을 기다리면 안 된다.
                callback_stats.input_queue_overflow += 1
            callback_stats.enqueue_ms.append(
                (time.perf_counter_ns() - enqueue_start_ns) / 1_000_000.0
            )
    except KeyboardInterrupt:
        # 장시간 테스트를 사용자가 중단해도 아래 종료 절차를 계속 수행한다.
        # 이를 생략하면 non-daemon worker가 input_queue.get()에서 대기하여
        # Python 프로세스가 끝나지 않을 수 있다.
        interrupted = True
        print("Interruption requested; shutting down worker safely...")

    stop_token_enqueued = enqueue_stop_token(input_queue, worker)

    # 마지막 정상 출력과 flush tail을 받기 위해 두 playback tick을 더 진행한다.
    for drain_offset in range(2):
        tick_index = attempted_frames + drain_offset
        drain_target_ns = start_ns + tick_index * period_ns
        callback_ns = wait_until_ns(drain_target_ns, pacing_timer)
        consume_playback_output(
            tick_index,
            start_ns,
            period_ns,
            output_queue,
            pending_outputs,
            callback_stats,
        )

    pacing_timer.close()

    join_timeout_seconds = max(5.0, args.queue_capacity * period_seconds + 1.0)
    worker.join(timeout=join_timeout_seconds)
    worker_join_timed_out = worker.is_alive()

    # Join 직전에 준비된 출력이 있을 수 있으므로 마지막으로 queue를 비운다.
    drain_output_queue(output_queue, pending_outputs, callback_stats)
    callback_stats.stale_output_frames += len(pending_outputs)
    pending_outputs.clear()

    actual_end_ns = time.perf_counter_ns()
    actual_wall_seconds = max(
        0.0, (actual_end_ns - start_ns) / 1_000_000_000.0
    )

    callback_jitter = safe_percentile_summary(callback_stats.callback_jitter_ms)
    callback_interval_error = signed_summary(
        callback_stats.callback_interval_error_ms
    )
    enqueue_timing = safe_percentile_summary(callback_stats.enqueue_ms)
    queue_wait = safe_percentile_summary(worker_stats.queue_wait_ms)
    completion_from_schedule = safe_percentile_summary(
        worker_stats.completion_from_schedule_ms
    )
    deadline_lateness = signed_summary(worker_stats.deadline_lateness_ms)
    processing_timing = safe_percentile_summary(
        worker_stats.processing_total_ms
    )
    playback_ready_margin = signed_summary(
        callback_stats.playback_ready_margin_ms
    )
    max_input_queue_depth = max(
        callback_stats.input_queue_depth_after_put, default=0
    )
    max_worker_queue_depth = max(
        worker_stats.input_queue_depth_after_get, default=0
    )

    # 모든 block이 queue와 scheduled deadline을 손실 없이 통과해야 PASS다.
    overall_passed = (
        worker_stats.exception is None
        and not interrupted
        and not worker_join_timed_out
        and stop_token_enqueued
        and attempted_frames == scheduled_frames
        and callback_stats.enqueued_input_frames == scheduled_frames
        and worker_stats.processed_frames == scheduled_frames
        and callback_stats.input_queue_overflow == 0
        and worker_stats.output_queue_overflow == 0
        and callback_stats.playback_underflow == 0
        and callback_stats.callback_period_miss_count == 0
        and worker_stats.deadline_miss_count == 0
        and worker_stats.sequence_gap_count == 0
        and worker_stats.non_finite_output_frames == 0
        and worker_stats.cache_is_finite
        and processing_timing["max_ms"] < period_ms
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_path = output_dir / f"gtcrn_realtime_pacing_{timestamp}_metrics.json"
    metrics: Dict[str, Any] = {
        "benchmark": {
            "name": "gtcrn_onnx_realtime_pacing",
            "kind": "absolute_deadline_producer_worker_simulation",
            "requested_seconds": args.seconds,
            "actual_wall_seconds_after_start": actual_wall_seconds,
            "scheduled_frames": scheduled_frames,
            "attempted_frames": attempted_frames,
            "period_samples": hop_length,
            "period_ms": period_ms,
            "sample_rate": sample_rate,
            "queue_capacity": args.queue_capacity,
            "warmup_frames": args.warmup_frames,
            "cpu_threads": args.threads,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "active_providers": session.get_providers(),
            "gtcrn_commit": git_commit(),
        },
        "config": config,
        "audio_source": {
            "input_path": str(input_path),
            "input_channels": input_channels,
            "source_samples": int(mix.size),
            "source_blocks": int(source_chunks.shape[0]),
            "source_is_looped_without_model_reset": True,
        },
        "callback": {
            "attempted_input_frames": callback_stats.attempted_input_frames,
            "enqueued_input_frames": callback_stats.enqueued_input_frames,
            "input_queue_overflow": callback_stats.input_queue_overflow,
            "period_miss_count": callback_stats.callback_period_miss_count,
            "scheduling_jitter": callback_jitter,
            "interval_error": callback_interval_error,
            "enqueue_time": enqueue_timing,
        },
        "worker": {
            "processed_frames": worker_stats.processed_frames,
            "sequence_gap_count": worker_stats.sequence_gap_count,
            "queue_wait": queue_wait,
            "completion_from_scheduled_callback": completion_from_schedule,
            "deadline_lateness": deadline_lateness,
            "deadline_miss_count": worker_stats.deadline_miss_count,
            "buffer": safe_percentile_summary(worker_stats.buffer_ms),
            "stft": safe_percentile_summary(worker_stats.stft_ms),
            "onnx": safe_percentile_summary(worker_stats.onnx_ms),
            "istft": safe_percentile_summary(worker_stats.istft_ms),
            "processing_total": processing_timing,
            "flush_ms": worker_stats.flush_ms,
            "cache_is_finite": worker_stats.cache_is_finite,
            "exception": worker_stats.exception,
        },
        "queues": {
            "capacity": args.queue_capacity,
            "input_overflow": callback_stats.input_queue_overflow,
            "output_overflow": worker_stats.output_queue_overflow,
            "max_input_depth_after_put": max_input_queue_depth,
            "max_input_depth_after_worker_get": max_worker_queue_depth,
        },
        "playback": {
            "startup_delay_ticks": 2,
            "startup_delay_ms": 2.0 * period_ms,
            "expected_frames": callback_stats.playback_expected_frames,
            "consumed_frames": callback_stats.playback_consumed_frames,
            "underflow": callback_stats.playback_underflow,
            "stale_output_frames": callback_stats.stale_output_frames,
            "duplicate_output_frames": callback_stats.duplicate_output_frames,
            "output_queue_overflow": worker_stats.output_queue_overflow,
            "emitted_output_frames": worker_stats.emitted_output_frames,
            "non_finite_output_frames": worker_stats.non_finite_output_frames,
            "ready_margin_before_scheduled_playback": playback_ready_margin,
        },
        "shutdown": {
            "interrupted_by_user": interrupted,
            "stop_token_enqueued": stop_token_enqueued,
            "worker_join_timed_out": worker_join_timed_out,
        },
        "result": {
            "passed": overall_passed,
            "note": (
                "Python pacing simulation only; WASAPI, resampling, device "
                "buffers, and physical round-trip latency are excluded."
            ),
        },
    }

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
        metrics_file.write("\n")

    print("[GTCRN ONNX real-time pacing test]")
    print(f"Provider: {', '.join(session.get_providers())}")
    print(
        f"Requested/scheduled duration: {args.seconds:.3f} s / "
        f"{scheduled_frames * period_seconds:.3f} s"
    )
    print(f"Period: {hop_length} samples = {period_ms:.4f} ms")
    print(
        "Frames scheduled/enqueued/processed: "
        f"{scheduled_frames}/{callback_stats.enqueued_input_frames}/"
        f"{worker_stats.processed_frames}"
    )
    print(
        "Callback jitter mean/P95/P99/max: "
        f"{callback_jitter['mean_ms']:.4f}/"
        f"{callback_jitter['p95_ms']:.4f}/"
        f"{callback_jitter['p99_ms']:.4f}/"
        f"{callback_jitter['max_ms']:.4f} ms"
    )
    print(
        "Queue wait mean/P95/P99/max: "
        f"{queue_wait['mean_ms']:.4f}/"
        f"{queue_wait['p95_ms']:.4f}/"
        f"{queue_wait['p99_ms']:.4f}/"
        f"{queue_wait['max_ms']:.4f} ms"
    )
    print(
        "Worker total mean/P95/P99/max: "
        f"{processing_timing['mean_ms']:.4f}/"
        f"{processing_timing['p95_ms']:.4f}/"
        f"{processing_timing['p99_ms']:.4f}/"
        f"{processing_timing['max_ms']:.4f} ms"
    )
    print(
        "Deadline/input overflow/output overflow/playback underflow: "
        f"{worker_stats.deadline_miss_count}/"
        f"{callback_stats.input_queue_overflow}/"
        f"{worker_stats.output_queue_overflow}/"
        f"{callback_stats.playback_underflow}"
    )
    print(
        "Max input queue depth / capacity: "
        f"{max_input_queue_depth}/{args.queue_capacity}"
    )
    print(f"Metrics JSON: {metrics_path}")

    if worker_stats.exception is not None:
        print("Worker exception:", file=sys.stderr)
        print(worker_stats.exception, file=sys.stderr)

    if overall_passed:
        print("GTCRN ONNX real-time pacing test passed.")
        return 0

    print("GTCRN ONNX real-time pacing test failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exception:
        print(f"Error: {exception}", file=sys.stderr)
        raise SystemExit(1)
