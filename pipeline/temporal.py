import bisect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PipelineConfig
from pipeline.detector import Detection
from pipeline.utils import (
    box_center_similarity,
    box_iou,
    l2_normalize as _l2_normalize,
    safe_slug as _safe_slug,
)
from pipeline.visualizer import _draw_corner_box, get_category_color_bgr

logger = logging.getLogger(__name__)


@dataclass
class FrameDetections:
    """Detections associated with a single decoded keyframe."""

    frame_idx: int
    detections: List[Detection]
    bgr_frame: Optional[np.ndarray] = None
    pts_sec: Optional[float] = None
    bgr_jpeg: Optional[bytes] = None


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


def _decode_frame(
    bgr_frame: Optional[np.ndarray],
    bgr_jpeg: Optional[bytes],
) -> Optional[np.ndarray]:
    """Return BGR frame directly or lazily decode from compressed JPEG bytes."""
    if bgr_frame is not None:
        return bgr_frame
    if bgr_jpeg:
        arr = np.frombuffer(bgr_jpeg, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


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


_HitRecord = Tuple[float, int, Detection, Optional[np.ndarray], Optional[bytes]]


def _cluster_hits(
    hits: List[_HitRecord],
    tau_gap: float,
    embed_dim: int,
    use_spatial_gating: bool,
    merge_min_iou: float,
    merge_min_cos_sim: float,
) -> List[List[_HitRecord]]:
    """Group same-class hits using time gap and optional 1-to-1 per-frame spatial association."""
    hits.sort(key=lambda h: (h[0], h[1]))
    if not use_spatial_gating:
        clusters: List[List[_HitRecord]] = []
        current: List[_HitRecord] = [hits[0]]
        for hit in hits[1:]:
            if (hit[0] - current[-1][0]) <= tau_gap:
                current.append(hit)
            else:
                clusters.append(current)
                current = [hit]
        clusters.append(current)
        return clusters

    # Detect class-level constant embeddings (e.g., YOLO26 label vectors) so cosine=1.0
    # never collapses distinct spatial objects into the same track.
    first_raw = hits[0][2].embedding
    if len(hits) > 1 and all(h[2].embedding is first_raw for h in hits[1:]):
        embs_are_constant = True
    else:
        first_emb = _l2_normalize(first_raw, embed_dim)
        embs_are_constant = len(hits) > 1 and all(
            np.allclose(_l2_normalize(h[2].embedding, embed_dim), first_emb, atol=1e-4)
            for h in hits[1:]
        )

    # Group chronologically by (timestamp, frame_idx) so same-frame objects never merge.
    frame_groups: List[Tuple[float, int, List[_HitRecord]]] = []
    for hit in hits:
        if not frame_groups or frame_groups[-1][1] != hit[1] or frame_groups[-1][0] != hit[0]:
            frame_groups.append((hit[0], hit[1], [hit]))
        else:
            frame_groups[-1][2].append(hit)

    active_tracks: List[List[_HitRecord]] = []
    finished_tracks: List[List[_HitRecord]] = []

    for t_curr, frame_idx, frame_hits in frame_groups:
        still_active: List[List[_HitRecord]] = []
        for track in active_tracks:
            if (t_curr - track[-1][0]) > tau_gap:
                finished_tracks.append(track)
            else:
                still_active.append(track)
        active_tracks = still_active

        # Build 1-to-1 assignment candidates between current frame detections and active tracks.
        candidates: List[Tuple[float, int, int]] = []
        for det_idx, hit in enumerate(frame_hits):
            box_curr = tuple(int(v) for v in hit[2].bbox[:4])
            emb_curr = _l2_normalize(hit[2].embedding, embed_dim)
            for trk_idx, track in enumerate(active_tracks):
                last_t, last_frame_idx, last_det, _, _ = track[-1]
                if last_frame_idx == frame_idx:
                    continue
                dt = t_curr - last_t
                last_box = tuple(int(v) for v in last_det.bbox[:4])
                iou = box_iou(box_curr, last_box)
                if embs_are_constant:
                    center_sim = box_center_similarity(box_curr, last_box, dt)
                    if iou >= merge_min_iou:
                        candidates.append((max(iou, center_sim), det_idx, trk_idx))
                    elif dt > 0.30 and center_sim >= 0.45:
                        candidates.append((center_sim * 0.5, det_idx, trk_idx))
                else:
                    last_emb = _l2_normalize(last_det.embedding, embed_dim)
                    cos_sim = float(np.dot(emb_curr, last_emb))
                    if iou >= merge_min_iou or cos_sim >= merge_min_cos_sim:
                        candidates.append((max(iou, cos_sim), det_idx, trk_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_dets: set[int] = set()
        matched_trks: set[int] = set()
        for _, det_idx, trk_idx in candidates:
            if det_idx in matched_dets or trk_idx in matched_trks:
                continue
            matched_dets.add(det_idx)
            matched_trks.add(trk_idx)
            active_tracks[trk_idx].append(frame_hits[det_idx])

        for det_idx, hit in enumerate(frame_hits):
            if det_idx not in matched_dets:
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
    pad_interval_bounds = bool(getattr(cfg, "pad_interval_bounds", True))
    single_hit_min_score = float(getattr(cfg, "single_hit_min_score", 0.45))

    # Hysteresis confirmation: when YOLO runs at a lower floor (yolo_conf_low), require
    # each consolidated interval's peak detection to reach yolo_conf.
    backend_norm = str(getattr(cfg, "backend", "yolo")).strip().lower()
    yolo_conf = float(getattr(cfg, "yolo_conf", 0.30))
    yolo_conf_low = float(getattr(cfg, "yolo_conf_low", 0.0) or 0.0)
    hysteresis_peak_min = (
        yolo_conf
        if (backend_norm == "yolo" and 0.0 < yolo_conf_low < yolo_conf)
        else 0.0
    )

    embed_dim = int(cfg.embed_dim)
    use_spatial_gating = bool(getattr(cfg, "use_spatial_gating", False))
    merge_min_iou = float(getattr(cfg, "merge_min_iou", 0.15))
    merge_min_cos_sim = float(getattr(cfg, "merge_min_cos_sim", 0.60))
    score_weighted = bool(getattr(cfg, "score_weighted_pooling", True))
    clip_crop_top_k = max(1, int(getattr(cfg, "clip_crop_top_k", 3)))
    clip_visual_weight = float(np.clip(getattr(cfg, "clip_visual_weight", 0.6), 0.0, 1.0))
    thumb_workers = max(1, int(getattr(cfg, "thumbnail_workers", 4)))
    thumb_root = Path(thumbnails_dir or cfg.thumbnails_dir)
    should_save_thumbs = (
        bool(getattr(cfg, "save_thumbnails", True))
        if save_thumbnails is None
        else bool(save_thumbnails)
    )

    detections_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    hits_by_class: Dict[str, List[_HitRecord]] = {}
    kf_time_set: set[float] = set()

    for item in frame_detections:
        frame_idx = int(item.frame_idx)
        t_i = float(item.pts_sec) if item.pts_sec is not None else (frame_idx / safe_fps)
        kf_time_set.add(t_i)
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
                (t_i, frame_idx, det, item.bgr_frame, item.bgr_jpeg)
            )

    all_kf_times = sorted(kf_time_set)
    cap_pad = min(tau_gap * 0.5, 0.75)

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
            raw_start = float(group[0][0])
            raw_end = float(group[-1][0])
            left_pad = 0.0
            right_pad = 0.0
            if pad_interval_bounds and len(all_kf_times) > 1 and cap_pad > 0.0:
                pos_s = bisect.bisect_left(all_kf_times, raw_start)
                if pos_s > 0:
                    left_pad = min(cap_pad, 0.5 * (raw_start - all_kf_times[pos_s - 1]))
                pos_e = bisect.bisect_right(all_kf_times, raw_end) - 1
                if 0 <= pos_e and pos_e + 1 < len(all_kf_times):
                    right_pad = min(cap_pad, 0.5 * (all_kf_times[pos_e + 1] - raw_end))

            t_start = max(0.0, raw_start - left_pad)
            t_end = raw_end + right_pad
            duration = t_end - t_start
            if duration < tau_min:
                continue

            peak_hit = max(group, key=lambda h: float(h[2].score))
            peak_score = float(peak_hit[2].score)
            if len(group) == 1:
                if peak_score < max(single_hit_min_score, hysteresis_peak_min):
                    continue
            elif hysteresis_peak_min > 0.0 and peak_score < hysteresis_peak_min:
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

            peak_frame_idx = int(peak_hit[1])
            peak_bbox = tuple(int(v) for v in peak_hit[2].bbox[:4])

            # Select up to clip_crop_top_k distinct-frame hits (always including peak) for CLIP crop encoding.
            crop_candidates: List[_HitRecord] = []
            seen_crop_frames: set[int] = set()
            for cand in sorted(group, key=lambda h: float(h[2].score), reverse=True):
                if cand[3] is None and not cand[4]:
                    continue
                if cand[1] in seen_crop_frames:
                    continue
                seen_crop_frames.add(cand[1])
                crop_candidates.append(cand)
                if len(crop_candidates) >= clip_crop_top_k:
                    break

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
                    "peak_bgr": peak_hit[3],
                    "peak_jpeg": peak_hit[4],
                    "crop_hits": crop_candidates,
                    "hit_count": len(group),
                }
            )

    raw_intervals.sort(key=lambda r: (r["t_start"], r["class_label"]))

    decoded_cache: Dict[int, Optional[np.ndarray]] = {}
    cache_lock = __import__("threading").Lock()

    def _get_decoded(
        frame_idx: int,
        bgr_frame: Optional[np.ndarray],
        bgr_jpeg: Optional[bytes],
    ) -> Optional[np.ndarray]:
        if bgr_frame is not None:
            return bgr_frame
        if not bgr_jpeg:
            return None
        with cache_lock:
            if frame_idx in decoded_cache:
                return decoded_cache[frame_idx]
        arr = _decode_frame(None, bgr_jpeg)
        with cache_lock:
            decoded_cache[frame_idx] = arr
        return arr

    # Optional batched CLIP multi-crop embedding blend (w_vis * visual + (1 - w_vis) * text)
    if (
        raw_intervals
        and crop_encoder is not None
        and bool(getattr(cfg, "use_clip_crop_embeddings", True))
    ):
        crop_owner_indices: List[int] = []
        crops_bgr: List[np.ndarray] = []
        for idx_r, rec in enumerate(raw_intervals):
            for hit in rec["crop_hits"]:
                frame_arr = _get_decoded(int(hit[1]), hit[3], hit[4])
                if frame_arr is None:
                    continue
                bbox_h = tuple(int(v) for v in hit[2].bbox[:4])
                crop_owner_indices.append(idx_r)
                crops_bgr.append(_crop_with_margin(frame_arr, bbox_h, margin_ratio=0.10))
        if crops_bgr:
            try:
                vis_embs = crop_encoder(crops_bgr)
                if len(vis_embs) == len(crop_owner_indices):
                    grouped_vis: Dict[int, List[np.ndarray]] = {}
                    for list_pos, rec_idx in enumerate(crop_owner_indices):
                        vis_vec = _l2_normalize(vis_embs[list_pos], embed_dim)
                        if float(np.linalg.norm(vis_vec)) > 0.0:
                            grouped_vis.setdefault(rec_idx, []).append(vis_vec)
                    label_cache: Dict[str, np.ndarray] = {}
                    for rec_idx, vecs in grouped_vis.items():
                        rec = raw_intervals[rec_idx]
                        vis_mean = _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0), embed_dim)
                        lbl = rec["class_label"]
                        if label_encoder is not None:
                            if lbl not in label_cache:
                                label_cache[lbl] = _l2_normalize(label_encoder(lbl), embed_dim)
                            txt_vec = label_cache[lbl]
                        else:
                            txt_vec = _l2_normalize(rec["embedding"], embed_dim)
                        rec["embedding"] = _l2_normalize(
                            clip_visual_weight * vis_mean + (1.0 - clip_visual_weight) * txt_vec,
                            embed_dim,
                        )
            except Exception as exc:
                logger.warning("CLIP crop encoding failed: %s", exc)

    def _write_one(args: Tuple[int, Dict[str, Any]]) -> str:
        vec_id, rec = args
        frame_arr = _get_decoded(int(rec["peak_frame_idx"]), rec["peak_bgr"], rec["peak_jpeg"])
        return _save_peak_thumbnail(
            frame=frame_arr,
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
    decoded_cache.clear()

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
