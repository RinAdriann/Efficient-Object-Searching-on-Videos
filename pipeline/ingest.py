from collections import deque
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
from typing import Any, Deque, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from config import PipelineConfig


@dataclass
class KeyframeItem:
    """Single retained keyframe with frame index, timestamp, and BGR image array."""

    frame_idx: int
    pts_sec: float
    bgr_frame: np.ndarray


FrameBatch = List[KeyframeItem]


@dataclass
class IngestStats:
    """Summary statistics collected during video ingestion and adaptive keyframe filtering."""

    video_id: str
    fps: float
    total_frames: int
    processed_frames: int
    r_drop_pct: float
    duration_sec: float
    calibrated_tau: Optional[float] = None
    calibrated_metric: Optional[str] = None
    detected_regime: Optional[str] = None


def compute_mad(curr_gray: np.ndarray, prev_gray: np.ndarray) -> float:
    """Compute pixel-level Mean Absolute Difference between two grayscale frames (Eq. 3.1)."""
    return float(np.mean(cv2.absdiff(curr_gray, prev_gray)))


def compute_block_max_mad(
    curr_gray: np.ndarray,
    prev_gray: np.ndarray,
    block_grid: Tuple[int, int] = (4, 4),
) -> float:
    """Compute maximum block-wise MAD over an M x N grid to catch small localized motion."""
    diff = cv2.absdiff(curr_gray, prev_gray)
    rows = max(1, int(block_grid[0]))
    cols = max(1, int(block_grid[1]))
    h, w = diff.shape[:2]
    rows = min(rows, h)
    cols = min(cols, w)

    max_mean = 0.0
    for row_strip in np.array_split(diff, rows, axis=0):
        for block in np.array_split(row_strip, cols, axis=1):
            if block.size:
                val = float(np.mean(block))
                if val > max_mean:
                    max_mean = val
    return max_mean


def _downscale_bgr(bgr_frame: np.ndarray, target_width: int = 160) -> np.ndarray:
    """Downscale BGR frame preserving aspect ratio for fast shake-invariant scoring."""
    h, w = bgr_frame.shape[:2]
    if w <= target_width:
        return bgr_frame
    new_h = max(1, int(round(h * (float(target_width) / float(w)))))
    return cv2.resize(bgr_frame, (int(target_width), new_h), interpolation=cv2.INTER_AREA)


def _compute_hs_hist(bgr_small: np.ndarray) -> np.ndarray:
    """Compute normalized 16x16 Hue-Saturation histogram invariant to small spatial shifts."""
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist


def compute_hsv_hist_diff(
    curr_bgr_small: np.ndarray,
    ref_bgr_small: np.ndarray,
) -> float:
    """Return correlation distance in [0, 1] between two downscaled frames' HSV histograms."""
    h_curr = _compute_hs_hist(curr_bgr_small)
    h_ref = _compute_hs_hist(ref_bgr_small)
    corr = float(cv2.compareHist(h_curr, h_ref, cv2.HISTCMP_CORREL))
    return float(max(0.0, min(1.0, 1.0 - corr)))


def _prepare_mad_gray(
    bgr_frame: np.ndarray,
    downscale_width: Optional[int] = None,
    blur_ksize: int = 0,
    clahe_obj: Optional[Any] = None,
) -> np.ndarray:
    """Build a grayscale copy for MAD without altering the original BGR frame."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    if downscale_width is not None and downscale_width > 0 and gray.shape[1] > downscale_width:
        h, w = gray.shape[:2]
        new_h = max(1, int(round(h * (float(downscale_width) / float(w)))))
        gray = cv2.resize(gray, (int(downscale_width), new_h), interpolation=cv2.INTER_AREA)
    if blur_ksize >= 3:
        k = int(blur_ksize)
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    if clahe_obj is not None:
        gray = clahe_obj.apply(gray)
    return gray


def calibrate_mad_for_video(
    video_path: str,
    cfg: PipelineConfig,
) -> Tuple[float, str, Optional[float], str]:
    """Probe sample frames across start/middle/end to auto-select MAD metric, tau, and heartbeat.

    Returns (tau_motion, mad_metric, max_gap_sec, detected_regime).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return float(cfg.tau_motion), str(cfg.mad_metric), cfg.mad_max_gap_sec, "unknown"

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        probe_budget = max(6, int(getattr(cfg, "mad_auto_probe_frames", 90)))
        block_grid = tuple(getattr(cfg, "mad_block_grid", (4, 4)))
        window = max(2, probe_budget // 3)

        if total_frames <= probe_budget:
            starts = [0]
            window = max(2, total_frames) if total_frames > 0 else probe_budget
        else:
            mid = max(0, (total_frames - window) // 2)
            end = max(0, total_frames - window)
            starts = [0, mid, end]

        global_diffs: List[float] = []
        block_diffs: List[float] = []
        for s in starts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s)
            prev_gray: Optional[np.ndarray] = None
            for _ in range(window):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                gray = _prepare_mad_gray(frame, downscale_width=160)
                if prev_gray is not None:
                    global_diffs.append(compute_mad(gray, prev_gray))
                    block_diffs.append(compute_block_max_mad(gray, prev_gray, block_grid=block_grid))
                prev_gray = gray
    finally:
        cap.release()

    if not global_diffs or not block_diffs:
        return 2.0, "block_max_mad", 1.0, "high_skippable"

    med_global = float(np.median(global_diffs))
    if med_global < 1.5:
        p75_block = float(np.percentile(block_diffs, 75))
        tau = float(np.clip(p75_block * 1.15, 2.0, 8.0))
        return round(tau, 3), "block_max_mad", 1.0, "high_skippable"
    if med_global < 6.0:
        p70_block = float(np.percentile(block_diffs, 70))
        tau = float(np.clip(p70_block, 3.5, 12.0))
        return round(tau, 3), "block_max_mad", 1.5, "moderate_skippable"

    p65_global = float(np.percentile(global_diffs, 65))
    tau = float(np.clip(p65_global, 6.0, 18.0))
    return round(tau, 3), "global_mad", None, "low_skippable"


def _try_open_decord(video_path: str, num_threads: int) -> Optional[Tuple[Any, float, int]]:
    """Attempt to open a video with Decord for multi-threaded CPU decoding."""
    try:
        from decord import VideoReader, cpu  # type: ignore[import-not-found]

        vr = VideoReader(video_path, ctx=cpu(0), num_threads=max(1, int(num_threads)))
        fps = float(vr.get_avg_fps() or 0.0)
        if fps <= 0.0:
            fps = 30.0
        return vr, fps, len(vr)
    except Exception:
        return None


class KeyframeBatchStream:
    """Iterable stream yielding mini-batches of keyframes and populating IngestStats."""

    def __init__(self, video_path: str, cfg: PipelineConfig) -> None:
        self.video_path: str = str(video_path)
        self.cfg: PipelineConfig = cfg
        self.stats: Optional[IngestStats] = None

    def __iter__(self) -> Iterator[FrameBatch]:
        cv2.setNumThreads(max(1, int(self.cfg.decoder_threads)))

        decoder_backend = str(getattr(self.cfg, "decoder_backend", "auto")).strip().lower()
        buffer_size = max(1, int(self.cfg.buffer_size))
        batch_size = max(1, int(self.cfg.batch_size))
        stride = max(1, int(self.cfg.static_stride_k))
        use_mad = bool(self.cfg.use_mad)
        auto_calibrate = bool(getattr(self.cfg, "auto_calibrate_mad", True))
        tau_motion = float(self.cfg.tau_motion)
        mad_metric = str(getattr(self.cfg, "mad_metric", "global_mad")).strip().lower()
        mad_max_gap_raw = getattr(self.cfg, "mad_max_gap_sec", None)
        mad_max_gap_sec = (
            float(mad_max_gap_raw)
            if mad_max_gap_raw is not None and float(mad_max_gap_raw) > 0.0
            else None
        )

        dt_min = min(0.35, max(0.20, float(getattr(self.cfg, "adaptive_min_gap_sec", 0.25))))
        dt_soft_max = max(dt_min, float(getattr(self.cfg, "adaptive_max_gap_sec", 1.5)))
        dt_hard_max = max(
            dt_soft_max, float(getattr(self.cfg, "adaptive_static_keepalive_sec", 2.5))
        )
        win_size = max(6, int(getattr(self.cfg, "adaptive_window_size", 30)))

        if not auto_calibrate and mad_metric not in ("global_mad", "block_max_mad"):
            raise ValueError(f"Unsupported mad_metric: {mad_metric!r}")

        mad_block_grid = tuple(getattr(self.cfg, "mad_block_grid", (4, 4)))
        mad_downscale_width = getattr(self.cfg, "mad_downscale_width", None)
        mad_blur_ksize = int(getattr(self.cfg, "mad_blur_ksize", 0) or 0)
        mad_use_clahe = bool(getattr(self.cfg, "mad_use_clahe", False))
        clahe_clip = float(getattr(self.cfg, "mad_clahe_clip_limit", 2.0))
        clahe_grid = tuple(getattr(self.cfg, "mad_clahe_tile_grid", (8, 8)))
        clahe_obj = (
            cv2.createCLAHE(
                clipLimit=clahe_clip,
                tileGridSize=(max(1, int(clahe_grid[0])), max(1, int(clahe_grid[1]))),
            )
            if mad_use_clahe
            else None
        )

        frame_queue: queue.Queue = queue.Queue(maxsize=buffer_size)
        stop_event = threading.Event()
        ready_event = threading.Event()
        sentinel = object()

        shared: dict = {
            "fps": 30.0,
            "total_frames": 0,
            "open_error": None,
            "runtime_error": None,
        }

        def _put_item(item: tuple) -> bool:
            while not stop_event.is_set():
                try:
                    frame_queue.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            cap: Optional[cv2.VideoCapture] = None
            total_frames = 0
            try:
                if decoder_backend in ("auto", "decord"):
                    decord_info = _try_open_decord(self.video_path, self.cfg.decoder_threads)
                    if decord_info is not None:
                        vr, fps, n_frames = decord_info
                        shared["fps"] = fps
                        total_frames = n_frames
                        ready_event.set()
                        indices = list(range(0, n_frames, stride))
                        chunk_size = max(1, min(32, buffer_size))
                        for start in range(0, len(indices), chunk_size):
                            if stop_event.is_set():
                                break
                            batch_idx = indices[start : start + chunk_size]
                            rgb_batch = vr.get_batch(batch_idx).asnumpy()
                            for frame_idx, rgb in zip(batch_idx, rgb_batch):
                                if stop_event.is_set():
                                    break
                                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                                if not _put_item((frame_idx, frame_idx / fps, bgr)):
                                    break
                        return
                    if decoder_backend == "decord":
                        shared["open_error"] = RuntimeError(
                            "decoder_backend='decord' requested, but decord is not installed or failed to open video."
                        )
                        ready_event.set()
                        return

                cap = cv2.VideoCapture(self.video_path)
                if not cap.isOpened():
                    shared["open_error"] = FileNotFoundError(
                        f"Could not open video stream: {self.video_path}"
                    )
                    ready_event.set()
                    return

                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps <= 0.0:
                    fps = 30.0
                shared["fps"] = fps
                ready_event.set()

                frame_idx = 0
                while not stop_event.is_set():
                    if stride > 1 and (frame_idx % stride != 0):
                        if not cap.grab():
                            break
                        total_frames += 1
                        frame_idx += 1
                        continue

                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    if not _put_item((frame_idx, frame_idx / fps, frame)):
                        break

                    total_frames += 1
                    frame_idx += 1
            except Exception as exc:
                shared["runtime_error"] = exc
                ready_event.set()
            finally:
                if cap is not None:
                    cap.release()
                shared["total_frames"] = total_frames
                while not stop_event.is_set():
                    try:
                        frame_queue.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop_event.is_set():
                    try:
                        frame_queue.put_nowait(sentinel)
                    except queue.Full:
                        pass

        producer = threading.Thread(
            target=_producer,
            name=f"ingest-{Path(self.video_path).stem}",
            daemon=False,
        )
        producer.start()

        processed_frames = 0
        completed_normally = False
        prev_ref_gray: Optional[np.ndarray] = None
        prev_ref_hist: Optional[np.ndarray] = None
        last_kf_ts: Optional[float] = None
        score_window: Deque[float] = deque(maxlen=win_size)
        global_diffs_seen: List[float] = []
        last_thr: float = 0.045
        batch: FrameBatch = []

        try:
            ready_event.wait()
            if shared["open_error"] is not None:
                raise shared["open_error"]

            while True:
                item = frame_queue.get()
                if item is sentinel:
                    completed_normally = True
                    break

                frame_idx, pts_sec, bgr_frame = item
                if not use_mad:
                    keep = True
                elif auto_calibrate:
                    if prev_ref_gray is None or prev_ref_hist is None or last_kf_ts is None:
                        keep = True
                        small = _downscale_bgr(bgr_frame, mad_downscale_width or 160)
                        prev_ref_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                        if mad_blur_ksize >= 3:
                            k = mad_blur_ksize if mad_blur_ksize % 2 == 1 else mad_blur_ksize + 1
                            prev_ref_gray = cv2.GaussianBlur(prev_ref_gray, (k, k), 0)
                        if clahe_obj is not None:
                            prev_ref_gray = clahe_obj.apply(prev_ref_gray)
                        prev_ref_hist = _compute_hs_hist(small)
                        last_kf_ts = pts_sec
                    else:
                        dt = pts_sec - last_kf_ts
                        if dt < dt_min:
                            # O(1) refractory cooldown caps peak rate to <= 4 KF/s under heavy ego-motion
                            keep = False
                        else:
                            small = _downscale_bgr(bgr_frame, mad_downscale_width or 160)
                            curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                            if mad_blur_ksize >= 3:
                                k = mad_blur_ksize if mad_blur_ksize % 2 == 1 else mad_blur_ksize + 1
                                curr_gray = cv2.GaussianBlur(curr_gray, (k, k), 0)
                            if clahe_obj is not None:
                                curr_gray = clahe_obj.apply(curr_gray)
                            curr_hist = _compute_hs_hist(small)

                            global_diff = compute_mad(curr_gray, prev_ref_gray) / 255.0
                            block_diff = (
                                compute_block_max_mad(curr_gray, prev_ref_gray, block_grid=mad_block_grid)
                                / 255.0
                            )
                            corr = float(cv2.compareHist(curr_hist, prev_ref_hist, cv2.HISTCMP_CORREL))
                            hist_diff = max(0.0, min(1.0, 1.0 - corr))
                            global_diffs_seen.append(global_diff)

                            if global_diff > 0.04:
                                # Continuous ego-motion / camera pan: rely primarily on shift-invariant HSV histogram
                                score = 0.80 * hist_diff + 0.20 * block_diff
                            else:
                                # Stationary / intermittent motion: prioritize localized block change
                                score = 0.65 * block_diff + 0.35 * hist_diff

                            if len(score_window) >= 6:
                                q25, med, q75 = np.percentile(score_window, [25, 50, 75])
                                thr = float(max(0.035, med + 0.75 * (q75 - q25)))
                            else:
                                thr = 0.045
                            score_window.append(score)
                            last_thr = thr

                            keep = (
                                score >= thr
                                or (dt >= dt_soft_max and score >= 0.015)
                                or dt >= dt_hard_max
                            )
                            if keep:
                                prev_ref_gray = curr_gray
                                prev_ref_hist = curr_hist
                                last_kf_ts = pts_sec
                else:
                    curr_gray = _prepare_mad_gray(
                        bgr_frame,
                        downscale_width=mad_downscale_width,
                        blur_ksize=mad_blur_ksize,
                        clahe_obj=clahe_obj,
                    )
                    if prev_ref_gray is None or last_kf_ts is None:
                        keep = True
                    else:
                        if mad_metric == "block_max_mad":
                            delta = compute_block_max_mad(
                                curr_gray, prev_ref_gray, block_grid=mad_block_grid
                            )
                        else:
                            delta = compute_mad(curr_gray, prev_ref_gray)
                        heartbeat = (
                            mad_max_gap_sec is not None
                            and (pts_sec - last_kf_ts) >= mad_max_gap_sec
                        )
                        keep = (delta >= tau_motion) or heartbeat
                    if keep:
                        prev_ref_gray = curr_gray
                        last_kf_ts = pts_sec

                if keep:
                    batch.append(
                        KeyframeItem(
                            frame_idx=frame_idx,
                            pts_sec=pts_sec,
                            bgr_frame=bgr_frame,
                        )
                    )
                    processed_frames += 1
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []

            if batch:
                yield batch
        finally:
            stop_event.set()
            while producer.is_alive():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    producer.join(timeout=0.05)
            producer.join(timeout=5.0)
            while True:
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    break

            fps_val = float(shared["fps"])
            total_val = int(shared["total_frames"])
            r_drop = (
                ((total_val - processed_frames) / total_val) * 100.0
                if total_val > 0
                else 0.0
            )
            duration_sec = (total_val / fps_val) if fps_val > 0.0 else 0.0

            cal_tau: Optional[float] = None
            cal_metric: Optional[str] = None
            det_regime: Optional[str] = None
            if use_mad and auto_calibrate:
                cal_metric = "adaptive_hybrid"
                cal_tau = round(last_thr * 255.0, 2)
                if global_diffs_seen:
                    med_g = float(np.median(global_diffs_seen))
                    if med_g < 0.012:
                        det_regime = "high_skippable"
                    elif med_g < 0.04:
                        det_regime = "moderate_skippable"
                    else:
                        det_regime = "low_skippable"
                else:
                    det_regime = "high_skippable"

            self.stats = IngestStats(
                video_id=Path(self.video_path).stem,
                fps=fps_val,
                total_frames=total_val,
                processed_frames=processed_frames,
                r_drop_pct=r_drop,
                duration_sec=duration_sec,
                calibrated_tau=cal_tau,
                calibrated_metric=cal_metric,
                detected_regime=det_regime,
            )

            if completed_normally and shared["runtime_error"] is not None:
                raise shared["runtime_error"]


def stream_keyframe_batches(video_path: str, cfg: PipelineConfig) -> KeyframeBatchStream:
    """Return an iterable KeyframeBatchStream yielding mini-batches of retained keyframes."""
    return KeyframeBatchStream(video_path=video_path, cfg=cfg)
