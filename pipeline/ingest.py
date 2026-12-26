from collections import deque
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
from typing import Any, Deque, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PipelineConfig
from pipeline.utils import box_iou

_MORPH_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)
_MORPH_DILATE_KERNEL = np.ones((5, 5), dtype=np.uint8)


def _quartiles_sorted(values: Sequence[float]) -> Tuple[float, float, float]:
    """Compute (q25, median, q75) using linear interpolation matching np.percentile."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        v = float(s[0])
        return v, v, v

    def _interp(p: float) -> float:
        idx = p * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return float(s[lo] + frac * (s[hi] - s[lo]))

    return _interp(0.25), _interp(0.50), _interp(0.75)


@dataclass
class KeyframeItem:
    """Single retained keyframe with frame index, timestamp, BGR array, and optional ROI metadata."""

    frame_idx: int
    pts_sec: float
    bgr_frame: np.ndarray
    motion_rois: Optional[List[Tuple[int, int, int, int]]] = None
    is_still_frame: bool = False
    bg_hist_changed: bool = False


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
    h, w = diff.shape[:2]
    rows = min(max(1, int(block_grid[0])), h)
    cols = min(max(1, int(block_grid[1])), w)
    block_means = cv2.resize(diff.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    return float(np.max(block_means)) if block_means.size else 0.0


def _extract_motion_rois(
    curr_gray: np.ndarray,
    prev_ref_gray: np.ndarray,
    frame_w: int,
    frame_h: int,
    padding_ratio: float = 0.35,
    max_crops: int = 2,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.55,
    min_crop_dim: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Extract padded global xyxy motion ROIs from frame differencing between downscaled grays."""
    if frame_w <= 0 or frame_h <= 0 or max_crops <= 0:
        return []
    gh, gw = curr_gray.shape[:2]
    if gh <= 0 or gw <= 0 or curr_gray.shape != prev_ref_gray.shape:
        return []

    diff = cv2.absdiff(curr_gray, prev_ref_gray)
    _, mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_OPEN_KERNEL)
    mask = cv2.dilate(mask, _MORPH_DILATE_KERNEL, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    sx = float(frame_w) / float(gw)
    sy = float(frame_h) / float(gh)
    frame_area = float(frame_w * frame_h)
    pad_r = max(0.0, float(padding_ratio))
    min_dim = max(0, int(min_crop_dim))

    candidates: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        gx1 = int(round(x * sx))
        gy1 = int(round(y * sy))
        gx2 = int(round((x + bw) * sx))
        gy2 = int(round((y + bh) * sy))
        gbw = gx2 - gx1
        gbh = gy2 - gy1
        area_ratio = float(gbw * gbh) / frame_area
        if area_ratio < float(min_area_ratio) or area_ratio > float(max_area_ratio):
            continue
        px = int(round(gbw * pad_r))
        py = int(round(gbh * pad_r))
        x1 = max(0, gx1 - px)
        y1 = max(0, gy1 - py)
        x2 = min(frame_w, gx2 + px)
        y2 = min(frame_h, gy2 + py)
        if min_dim > 0:
            target_w = min(frame_w, min_dim)
            if (x2 - x1) < target_w:
                cx = 0.5 * (x1 + x2)
                x1 = int(round(cx - 0.5 * target_w))
                x2 = x1 + target_w
                if x1 < 0:
                    x1, x2 = 0, target_w
                elif x2 > frame_w:
                    x1, x2 = frame_w - target_w, frame_w
            target_h = min(frame_h, min_dim)
            if (y2 - y1) < target_h:
                cy = 0.5 * (y1 + y2)
                y1 = int(round(cy - 0.5 * target_h))
                y2 = y1 + target_h
                if y1 < 0:
                    y1, y2 = 0, target_h
                elif y2 > frame_h:
                    y1, y2 = frame_h - target_h, frame_h
        if (x2 - x1) >= 16 and (y2 - y1) >= 16:
            candidates.append((x1, y1, x2, y2))

    if not candidates:
        return []

    # Merge overlapping ROIs (IoU >= 0.30) and return up to max_crops largest regions.
    candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    merged: List[Tuple[int, int, int, int]] = []
    for box in candidates:
        placed = False
        for idx, existing in enumerate(merged):
            if box_iou(box, existing) >= 0.30:
                merged[idx] = (
                    min(existing[0], box[0]),
                    min(existing[1], box[1]),
                    max(existing[2], box[2]),
                    max(existing[3], box[3]),
                )
                placed = True
                break
        if not placed:
            merged.append(box)
    merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return merged[: int(max_crops)]


def _downscale_bgr(bgr_frame: np.ndarray, target_width: int = 160) -> np.ndarray:
    """Downscale BGR/RGB frame preserving aspect ratio for fast shake-invariant scoring."""
    h, w = bgr_frame.shape[:2]
    if w <= target_width:
        return bgr_frame
    new_h = max(1, int(round(h * (float(target_width) / float(w)))))
    return cv2.resize(bgr_frame, (int(target_width), new_h), interpolation=cv2.INTER_AREA)


def _compute_hsv_hist(
    small_frame: np.ndarray,
    is_rgb: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute L1-normalized (16x8 H-S, 16-bin V) histograms invariant to small spatial shifts."""
    code = cv2.COLOR_RGB2HSV if is_rgb else cv2.COLOR_BGR2HSV
    hsv = cv2.cvtColor(small_frame, code)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist_hs, hist_hs, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])
    cv2.normalize(hist_v, hist_v, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist_hs, hist_v


def _hsv_hist_distance(
    curr_hists: Tuple[np.ndarray, np.ndarray],
    ref_hists: Tuple[np.ndarray, np.ndarray],
) -> float:
    """Compute Bhattacharyya distance in [0, 1] combining H-S (0.70) and V luminance (0.30)."""
    b_hs = float(cv2.compareHist(curr_hists[0], ref_hists[0], cv2.HISTCMP_BHATTACHARYYA))
    b_v = float(cv2.compareHist(curr_hists[1], ref_hists[1], cv2.HISTCMP_BHATTACHARYYA))
    if not np.isfinite(b_hs):
        b_hs = 0.0
    if not np.isfinite(b_v):
        b_v = 0.0
    dist = 0.70 * b_hs + 0.30 * b_v
    return float(max(0.0, min(1.0, dist)))


def compute_hsv_hist_diff(
    curr_bgr_small: np.ndarray,
    ref_bgr_small: np.ndarray,
    is_rgb: bool = False,
) -> float:
    """Return luminance-aware Bhattacharyya distance in [0, 1] between two downscaled frames."""
    return _hsv_hist_distance(
        _compute_hsv_hist(curr_bgr_small, is_rgb=is_rgb),
        _compute_hsv_hist(ref_bgr_small, is_rgb=is_rgb),
    )


def _compute_diff_metrics(
    curr_gray: np.ndarray,
    prev_ref_gray: np.ndarray,
    block_grid: Tuple[int, int],
    exposure_damp: bool = False,
    prev_ref_f32: Optional[np.ndarray] = None,
    prev_ref_mean: Optional[float] = None,
) -> Tuple[float, float]:
    """Return (global_diff, block_diff) normalized to [0, 1], with optional mild exposure damping."""
    if exposure_damp:
        mean_curr = float(np.mean(curr_gray))
        mean_ref = float(np.mean(prev_ref_gray)) if prev_ref_mean is None else prev_ref_mean
        if abs(mean_curr - mean_ref) < 15.0:
            ref_f32 = prev_ref_gray.astype(np.float32) if prev_ref_f32 is None else prev_ref_f32
            diff_f = np.abs((curr_gray.astype(np.float32) - mean_curr) - (ref_f32 - mean_ref))
            global_diff = float(np.mean(diff_f)) / 255.0
            h, w = diff_f.shape[:2]
            rows = min(max(1, int(block_grid[0])), h)
            cols = min(max(1, int(block_grid[1])), w)
            block_means = cv2.resize(diff_f, (cols, rows), interpolation=cv2.INTER_AREA)
            block_diff = (float(np.max(block_means)) / 255.0) if block_means.size else 0.0
            return global_diff, block_diff

    diff = cv2.absdiff(curr_gray, prev_ref_gray)
    global_diff = float(np.mean(diff)) / 255.0
    h, w = diff.shape[:2]
    rows = min(max(1, int(block_grid[0])), h)
    cols = min(max(1, int(block_grid[1])), w)
    block_means = cv2.resize(diff.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    block_diff = (float(np.max(block_means)) / 255.0) if block_means.size else 0.0
    return global_diff, block_diff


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
    """Optional offline probing helper to estimate MAD metric, tau, and heartbeat.

    Not invoked automatically by KeyframeBatchStream when auto_calibrate_mad=True
    (which uses the single-pass online adaptive_hybrid scorer).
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

        dt_min = max(0.0, float(getattr(self.cfg, "adaptive_min_gap_sec", 0.25)))
        dt_soft_max = max(dt_min, float(getattr(self.cfg, "adaptive_max_gap_sec", 1.5)))
        dt_hard_max = max(
            dt_soft_max, float(getattr(self.cfg, "adaptive_static_keepalive_sec", 2.5))
        )
        win_size = max(6, int(getattr(self.cfg, "adaptive_window_size", 30)))
        adaptive_use_blur = bool(getattr(self.cfg, "adaptive_use_blur", True))

        if not auto_calibrate and mad_metric not in ("global_mad", "block_max_mad"):
            raise ValueError(f"Unsupported mad_metric: {mad_metric!r}")

        mad_block_grid = tuple(getattr(self.cfg, "mad_block_grid", (4, 4)))
        mad_downscale_width = getattr(self.cfg, "mad_downscale_width", None)
        mad_blur_ksize = int(getattr(self.cfg, "mad_blur_ksize", 0) or 0)
        auto_blur_ksize = mad_blur_ksize if mad_blur_ksize >= 3 else (3 if adaptive_use_blur else 0)
        if auto_blur_ksize >= 3 and auto_blur_ksize % 2 == 0:
            auto_blur_ksize += 1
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
                                if not _put_item((frame_idx, frame_idx / fps, rgb, True)):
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
                prev_pts_msec = -1.0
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

                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    if pos_msec > 0.0 and pos_msec > prev_pts_msec:
                        pts_sec = pos_msec / 1000.0
                        prev_pts_msec = pos_msec
                    else:
                        pts_sec = frame_idx / fps
                        prev_pts_msec = pts_sec * 1000.0

                    if not _put_item((frame_idx, pts_sec, frame, False)):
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
        prev_ref_f32: Optional[np.ndarray] = None
        prev_ref_mean: Optional[float] = None
        prev_ref_hists: Optional[Tuple[np.ndarray, np.ndarray]] = None
        last_still_hists: Optional[Tuple[np.ndarray, np.ndarray]] = None
        had_motion_since_still: bool = False
        last_kf_ts: Optional[float] = None
        last_emitted_idx: Optional[int] = None
        last_seen: Optional[Tuple[int, float, np.ndarray, bool, float]] = None
        score_window: Deque[float] = deque(maxlen=win_size)
        global_diffs_seen: List[float] = []
        last_thr: float = 0.045
        batch: FrameBatch = []

        enable_roi_zoom = bool(getattr(self.cfg, "enable_motion_roi_zoom", False))
        roi_padding = float(getattr(self.cfg, "roi_padding_ratio", 0.35))
        roi_max_crops = int(getattr(self.cfg, "roi_max_crops", 2))
        roi_min_area = float(getattr(self.cfg, "roi_min_area_ratio", 0.005))
        roi_max_area = float(getattr(self.cfg, "roi_max_area_ratio", 0.55))
        roi_min_source_dim = int(getattr(self.cfg, "roi_min_source_dim", 640))
        roi_min_crop_dim = int(getattr(self.cfg, "roi_min_crop_dim", 192))

        def _to_bgr(frame_arr: np.ndarray, is_rgb_flag: bool) -> np.ndarray:
            return cv2.cvtColor(frame_arr, cv2.COLOR_RGB2BGR) if is_rgb_flag else frame_arr

        try:
            ready_event.wait()
            if shared["open_error"] is not None:
                raise shared["open_error"]

            while True:
                item = frame_queue.get()
                if item is sentinel:
                    completed_normally = True
                    break

                frame_idx, pts_sec, raw_frame, is_rgb = item
                frame_score = 0.0
                motion_rois: Optional[List[Tuple[int, int, int, int]]] = None
                is_still_frame = False
                bg_hist_changed = False
                if not use_mad:
                    keep = True
                elif auto_calibrate:
                    if prev_ref_gray is None or prev_ref_hists is None or last_kf_ts is None:
                        keep = True
                        is_still_frame = True
                        bg_hist_changed = True
                        small = _downscale_bgr(raw_frame, mad_downscale_width or 160)
                        gray_code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
                        prev_ref_gray = cv2.cvtColor(small, gray_code)
                        if auto_blur_ksize >= 3:
                            prev_ref_gray = cv2.GaussianBlur(
                                prev_ref_gray, (auto_blur_ksize, auto_blur_ksize), 0
                            )
                        if clahe_obj is not None:
                            prev_ref_gray = clahe_obj.apply(prev_ref_gray)
                        prev_ref_f32 = prev_ref_gray.astype(np.float32)
                        prev_ref_mean = float(np.mean(prev_ref_f32))
                        prev_ref_hists = _compute_hsv_hist(small, is_rgb=is_rgb)
                        last_still_hists = prev_ref_hists
                        had_motion_since_still = False
                        last_kf_ts = pts_sec
                    else:
                        dt = pts_sec - last_kf_ts
                        if dt < dt_min:
                            # Refractory cooldown caps peak rate under heavy ego-motion
                            keep = False
                        else:
                            small = _downscale_bgr(raw_frame, mad_downscale_width or 160)
                            gray_code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
                            curr_gray = cv2.cvtColor(small, gray_code)
                            if auto_blur_ksize >= 3:
                                curr_gray = cv2.GaussianBlur(
                                    curr_gray, (auto_blur_ksize, auto_blur_ksize), 0
                                )
                            if clahe_obj is not None:
                                curr_gray = clahe_obj.apply(curr_gray)
                            curr_hists = _compute_hsv_hist(small, is_rgb=is_rgb)

                            global_diff, block_diff = _compute_diff_metrics(
                                curr_gray,
                                prev_ref_gray,
                                block_grid=mad_block_grid,
                                exposure_damp=True,
                                prev_ref_f32=prev_ref_f32,
                                prev_ref_mean=prev_ref_mean,
                            )
                            hist_diff = _hsv_hist_distance(curr_hists, prev_ref_hists)
                            global_diffs_seen.append(global_diff)

                            w_ego = float(np.clip((global_diff - 0.015) / 0.045, 0.0, 1.0))
                            w_hist = 0.35 + 0.45 * w_ego
                            score = w_hist * hist_diff + (1.0 - w_hist) * block_diff
                            frame_score = score

                            if len(score_window) >= 6:
                                q25, med, q75 = _quartiles_sorted(score_window)
                                thr = float(max(0.035, med + 0.75 * (q75 - q25)))
                            else:
                                thr = 0.045
                            score_window.append(min(score, thr * 1.25))
                            last_thr = thr

                            keep = (
                                score >= thr
                                or (dt >= dt_soft_max and score >= 0.015)
                                or dt >= dt_hard_max
                            )
                            if keep:
                                is_still_frame = (global_diff < 0.012 and block_diff < 0.035)
                                if is_still_frame:
                                    bg_hist_changed = (
                                        last_still_hists is None
                                        or had_motion_since_still
                                        or _hsv_hist_distance(curr_hists, last_still_hists) >= 0.12
                                    )
                                    if bg_hist_changed:
                                        last_still_hists = curr_hists
                                    had_motion_since_still = False
                                else:
                                    had_motion_since_still = True
                                    if enable_roi_zoom and global_diff < 0.025:
                                        fh, fw = raw_frame.shape[:2]
                                        if max(fw, fh) >= roi_min_source_dim:
                                            motion_rois = _extract_motion_rois(
                                                curr_gray,
                                                prev_ref_gray,
                                                frame_w=fw,
                                                frame_h=fh,
                                                padding_ratio=roi_padding,
                                                max_crops=roi_max_crops,
                                                min_area_ratio=roi_min_area,
                                                max_area_ratio=roi_max_area,
                                                min_crop_dim=roi_min_crop_dim,
                                            )
                                prev_ref_gray = curr_gray
                                prev_ref_f32 = curr_gray.astype(np.float32)
                                prev_ref_mean = float(np.mean(prev_ref_f32))
                                prev_ref_hists = curr_hists
                                last_kf_ts = pts_sec

                    last_seen = (frame_idx, pts_sec, raw_frame, is_rgb, frame_score)
                else:
                    bgr_for_mad = _to_bgr(raw_frame, is_rgb)
                    curr_gray = _prepare_mad_gray(
                        bgr_for_mad,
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
                            bgr_frame=_to_bgr(raw_frame, is_rgb),
                            motion_rois=motion_rois,
                            is_still_frame=is_still_frame,
                            bg_hist_changed=bg_hist_changed,
                        )
                    )
                    last_emitted_idx = frame_idx
                    processed_frames += 1
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []

            if (
                completed_normally
                and use_mad
                and auto_calibrate
                and last_kf_ts is not None
                and last_seen is not None
            ):
                l_idx, l_pts, l_frame, l_is_rgb, l_score = last_seen
                tail_dt = l_pts - last_kf_ts
                if l_idx != last_emitted_idx and (
                    tail_dt >= dt_soft_max or (tail_dt >= dt_min and l_score >= 0.015)
                ):
                    batch.append(
                        KeyframeItem(
                            frame_idx=l_idx,
                            pts_sec=l_pts,
                            bgr_frame=_to_bgr(l_frame, l_is_rgb),
                        )
                    )
                    processed_frames += 1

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
