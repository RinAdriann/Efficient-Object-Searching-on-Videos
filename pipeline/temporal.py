from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PipelineConfig
from pipeline.detector import Detection, _compute_iou
from pipeline.visualizer import _draw_corner_box, get_category_color_bgr


@dataclass
class FrameDetections:
    """Detections associated with a single decoded keyframe."""

    frame_idx: int
    detections: List[Detection]
    bgr_frame: Optional[np.ndarray] = None
    pts_sec: Optional[float] = None


@dataclass
class TemporalInterval:
    """Merged temporal object interval ready for Component B vector indexing."""

    vec_id: int
    v_id: str
    class_label: str
    t_start: float
    t_end: float
    duration: float
    s: float
    embedding: np.ndarray
    p_thumb: str
    peak_frame_idx: int
    peak_score: float
    hit_count: int


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned or "item"


def _l2_normalize(vec: np.ndarray, embed_dim: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size < embed_dim:
        padded = np.zeros(embed_dim, dtype=np.float32)
        padded[: arr.size] = arr
        arr = padded
    elif arr.size > embed_dim:
        arr = arr[:embed_dim]
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _save_peak_thumbnail(
    frame: Optional[np.ndarray],
    thumbnails_dir: Path,
    video_id: str,
    class_label: str,
    interval_idx: int,
    peak_frame_idx: int,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    mean_score: Optional[float] = None,
) -> str:
    if frame is None:
        return ""
    thumbnails_dir.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    if bbox is not None:
        label_text = (
            f"{class_label} ({mean_score:.2f})"
            if mean_score is not None
            else class_label
        )
        _draw_corner_box(
            annotated,
            bbox=bbox,
            color_bgr=get_category_color_bgr(class_label),
            label_text=label_text,
        )
    filename = (
        f"{_safe_slug(video_id)}_{_safe_slug(class_label)}_"
        f"{interval_idx:04d}_f{peak_frame_idx}.jpg"
    )
    out_path = thumbnails_dir / filename
    ok = cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise IOError(f"Failed to write thumbnail image to {out_path}")
    return str(out_path)


def _cluster_hits(
    hits: List[Tuple[float, int, Detection, Optional[np.ndarray]]],
    tau_gap: float,
    embed_dim: int,
    use_spatial_gating: bool,
    merge_min_iou: float,
    merge_min_cos_sim: float,
) -> List[List[Tuple[float, int, Detection, Optional[np.ndarray]]]]:
    """Group same-class hits using time gap and optional IoU/cosine spatial association."""
    hits.sort(key=lambda h: (h[0], h[1]))
    if not use_spatial_gating:
        clusters: List[List[Tuple[float, int, Detection, Optional[np.ndarray]]]] = []
        current: List[Tuple[float, int, Detection, Optional[np.ndarray]]] = [hits[0]]
        for hit in hits[1:]:
            if (hit[0] - current[-1][0]) <= tau_gap:
                current.append(hit)
            else:
                clusters.append(current)
                current = [hit]
        clusters.append(current)
        return clusters

    active_tracks: List[List[Tuple[float, int, Detection, Optional[np.ndarray]]]] = []
    finished_tracks: List[List[Tuple[float, int, Detection, Optional[np.ndarray]]]] = []

    for hit in hits:
        t_curr = hit[0]
        box_curr = tuple(int(v) for v in hit[2].bbox[:4])
        emb_curr = _l2_normalize(hit[2].embedding, embed_dim)

        still_active: List[List[Tuple[float, int, Detection, Optional[np.ndarray]]]] = []
        for track in active_tracks:
            if (t_curr - track[-1][0]) > tau_gap:
                finished_tracks.append(track)
            else:
                still_active.append(track)
        active_tracks = still_active

        best_idx = -1
        best_affinity = -1.0
        for idx, track in enumerate(active_tracks):
            last_det = track[-1][2]
            last_box = tuple(int(v) for v in last_det.bbox[:4])
            last_emb = _l2_normalize(last_det.embedding, embed_dim)
            iou = _compute_iou(box_curr, last_box)
            cos_sim = float(np.dot(emb_curr, last_emb))
            if iou >= merge_min_iou or cos_sim >= merge_min_cos_sim:
                affinity = max(iou, cos_sim)
                if affinity > best_affinity:
                    best_affinity = affinity
                    best_idx = idx

        if best_idx >= 0:
            active_tracks[best_idx].append(hit)
        else:
            active_tracks.append([hit])

    finished_tracks.extend(active_tracks)
    return finished_tracks


def _crop_with_margin(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    margin_ratio: float = 0.10,
) -> np.ndarray:
    """Extract a bounding-box crop with a small context margin for CLIP encoding."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = int(round(bw * margin_ratio))
    my = int(round(bh * margin_ratio))
    cx1 = max(0, min(w - 1, x1 - mx))
    cy1 = max(0, min(h - 1, y1 - my))
    cx2 = max(cx1 + 1, min(w, x2 + mx))
    cy2 = max(cy1 + 1, min(h, y2 + my))
    return frame[cy1:cy2, cx1:cx2]


def build_temporal_intervals(
    frame_detections: Sequence[FrameDetections],
    video_id: str,
    fps: float,
    cfg: PipelineConfig,
    thumbnails_dir: Optional[str] = None,
    save_thumbnails: Optional[bool] = None,
    crop_encoder: Optional[Callable[[Sequence[np.ndarray]], np.ndarray]] = None,
    label_encoder: Optional[Callable[[str], np.ndarray]] = None,
) -> Tuple[List[TemporalInterval], Dict[int, List[Dict[str, Any]]]]:
    """Group frame detections into merged temporal intervals and per-frame UI lookup."""
    safe_fps = float(fps) if fps and fps > 0.0 else 30.0
    tau_gap = float(cfg.tau_gap)
    tau_min = float(cfg.tau_min)
    embed_dim = int(cfg.embed_dim)
    use_spatial_gating = bool(getattr(cfg, "use_spatial_gating", False))
    merge_min_iou = float(getattr(cfg, "merge_min_iou", 0.15))
    merge_min_cos_sim = float(getattr(cfg, "merge_min_cos_sim", 0.60))
    score_weighted = bool(getattr(cfg, "score_weighted_pooling", True))
    thumb_workers = max(1, int(getattr(cfg, "thumbnail_workers", 4)))
    thumb_root = Path(thumbnails_dir or cfg.thumbnails_dir)
    should_save_thumbs = (
        bool(getattr(cfg, "save_thumbnails", True))
        if save_thumbnails is None
        else bool(save_thumbnails)
    )

    detections_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    hits_by_class: Dict[str, List[Tuple[float, int, Detection, Optional[np.ndarray]]]] = {}

    for item in frame_detections:
        frame_idx = int(item.frame_idx)
        t_i = float(item.pts_sec) if item.pts_sec is not None else (frame_idx / safe_fps)
        frame_records = detections_by_frame.setdefault(frame_idx, [])

        for det in item.detections:
            label = str(det.class_label).strip().lower()
            bbox = tuple(int(v) for v in det.bbox[:4])
            score = float(det.score)
            frame_records.append(
                {
                    "class_label": label,
                    "bbox": bbox,
                    "score": score,
                }
            )
            hits_by_class.setdefault(label, []).append(
                (t_i, frame_idx, det, item.bgr_frame)
            )

    raw_intervals: List[Dict[str, Any]] = []
    for class_label, hits in hits_by_class.items():
        clusters = _cluster_hits(
            hits=hits,
            tau_gap=tau_gap,
            embed_dim=embed_dim,
            use_spatial_gating=use_spatial_gating,
            merge_min_iou=merge_min_iou,
            merge_min_cos_sim=merge_min_cos_sim,
        )

        for group in clusters:
            t_start = float(group[0][0])
            t_end = float(group[-1][0])
            duration = t_end - t_start
            if duration < tau_min:
                continue

            scores = np.array([float(h[2].score) for h in group], dtype=np.float32)
            mean_score = float(np.mean(scores))

            embs = np.stack(
                [_l2_normalize(h[2].embedding, embed_dim) for h in group],
                axis=0,
            )
            if score_weighted:
                weights = np.clip(scores, 1e-4, None)[:, None]
                pooled = np.sum(embs * weights, axis=0) / np.sum(weights)
            else:
                pooled = np.mean(embs, axis=0)
            mean_emb = _l2_normalize(pooled, embed_dim)

            peak_hit = max(group, key=lambda h: float(h[2].score))
            peak_frame_idx = int(peak_hit[1])
            peak_score = float(peak_hit[2].score)
            peak_bbox = tuple(int(v) for v in peak_hit[2].bbox[:4])
            peak_bgr = peak_hit[3]

            raw_intervals.append(
                {
                    "class_label": class_label,
                    "t_start": t_start,
                    "t_end": t_end,
                    "duration": float(duration),
                    "s": mean_score,
                    "embedding": mean_emb,
                    "peak_frame_idx": peak_frame_idx,
                    "peak_score": peak_score,
                    "peak_bbox": peak_bbox,
                    "peak_bgr": peak_bgr,
                    "hit_count": len(group),
                }
            )

    raw_intervals.sort(key=lambda r: (r["t_start"], r["class_label"]))

    # Optional batched CLIP peak-crop embedding blend (0.6 visual + 0.4 text) for Component B Faiss
    if (
        raw_intervals
        and crop_encoder is not None
        and bool(getattr(cfg, "use_clip_crop_embeddings", True))
    ):
        crop_indices: List[int] = []
        crops_bgr: List[np.ndarray] = []
        for idx_r, rec in enumerate(raw_intervals):
            if rec["peak_bgr"] is not None:
                crop_indices.append(idx_r)
                crops_bgr.append(_crop_with_margin(rec["peak_bgr"], rec["peak_bbox"], margin_ratio=0.10))
        if crops_bgr:
            try:
                vis_embs = crop_encoder(crops_bgr)
                if len(vis_embs) == len(crop_indices):
                    label_cache: Dict[str, np.ndarray] = {}
                    for list_pos, rec_idx in enumerate(crop_indices):
                        rec = raw_intervals[rec_idx]
                        vis_vec = _l2_normalize(vis_embs[list_pos], embed_dim)
                        if float(np.linalg.norm(vis_vec)) <= 0.0:
                            continue
                        lbl = rec["class_label"]
                        if label_encoder is not None:
                            if lbl not in label_cache:
                                label_cache[lbl] = _l2_normalize(label_encoder(lbl), embed_dim)
                            txt_vec = label_cache[lbl]
                        else:
                            txt_vec = _l2_normalize(rec["embedding"], embed_dim)
                        rec["embedding"] = _l2_normalize(0.6 * vis_vec + 0.4 * txt_vec, embed_dim)
            except Exception:
                pass

    def _write_one(args: Tuple[int, Dict[str, Any]]) -> str:
        vec_id, rec = args
        return _save_peak_thumbnail(
            frame=rec["peak_bgr"],
            thumbnails_dir=thumb_root,
            video_id=video_id,
            class_label=rec["class_label"],
            interval_idx=vec_id,
            peak_frame_idx=rec["peak_frame_idx"],
            bbox=rec["peak_bbox"],
            mean_score=rec["s"],
        )

    if should_save_thumbs and raw_intervals:
        if thumb_workers > 1 and len(raw_intervals) > 1:
            with ThreadPoolExecutor(max_workers=min(thumb_workers, len(raw_intervals))) as pool:
                thumb_paths = list(pool.map(_write_one, enumerate(raw_intervals)))
        else:
            thumb_paths = [_write_one(item) for item in enumerate(raw_intervals)]
    else:
        thumb_paths = [""] * len(raw_intervals)

    intervals: List[TemporalInterval] = []
    for vec_id, (rec, p_thumb) in enumerate(zip(raw_intervals, thumb_paths)):
        intervals.append(
            TemporalInterval(
                vec_id=vec_id,
                v_id=str(video_id),
                class_label=rec["class_label"],
                t_start=rec["t_start"],
                t_end=rec["t_end"],
                duration=rec["duration"],
                s=rec["s"],
                embedding=rec["embedding"],
                p_thumb=p_thumb,
                peak_frame_idx=rec["peak_frame_idx"],
                peak_score=rec["peak_score"],
                hit_count=rec["hit_count"],
            )
        )

    return intervals, detections_by_frame
