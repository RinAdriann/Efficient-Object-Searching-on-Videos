import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

HIGH_CONTRAST_HEX_PALETTE: Tuple[str, ...] = (
    "#FF7043",  # coral-amber
    "#00E5FF",  # teal-cyan
    "#B388FF",  # violet
    "#76FF03",  # lime
    "#FFD740",  # amber
)


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    raw = hex_color.lstrip("#")
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return (b, g, r)


def get_category_color_hex(class_label: str) -> str:
    """Return a deterministic high-contrast hex color for a given class label."""
    normalized = str(class_label).strip().lower()
    digest = hashlib.md5(normalized.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % len(HIGH_CONTRAST_HEX_PALETTE)
    return HIGH_CONTRAST_HEX_PALETTE[idx]


def get_category_color_bgr(class_label: str) -> Tuple[int, int, int]:
    """Return a deterministic high-contrast BGR tuple for OpenCV drawing."""
    return _hex_to_bgr(get_category_color_hex(class_label))


def _resolve_frame_detections(
    frame_idx: int,
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    max_frame_delta: int,
) -> List[Dict[str, Any]]:
    if not detections_by_frame:
        return []
    if frame_idx in detections_by_frame:
        return detections_by_frame[frame_idx]

    nearest_key: Optional[int] = None
    best_dist = max_frame_delta + 1
    for key in detections_by_frame.keys():
        dist = abs(int(key) - frame_idx)
        if dist < best_dist:
            best_dist = dist
            nearest_key = int(key)
    if nearest_key is not None and best_dist <= max_frame_delta:
        return detections_by_frame[nearest_key]
    return []


def _draw_corner_box(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color_bgr: Tuple[int, int, int],
    label_text: str,
) -> None:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w - 1, int(bbox[2])))
    y2 = max(y1 + 1, min(h - 1, int(bbox[3])))

    # Thin inner border for clean spatial framing
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, thickness=1, lineType=cv2.LINE_AA)

    # Thick L-shaped corner brackets
    box_w = x2 - x1
    box_h = y2 - y1
    corner_len = max(8, min(22, int(min(box_w, box_h) * 0.25)))
    t = 3

    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color_bgr, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color_bgr, t, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color_bgr, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color_bgr, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color_bgr, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color_bgr, t, cv2.LINE_AA)

    # Filled label pill with dark text for high contrast
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    text_thickness = 1
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thickness)
    pad_x = 6
    pad_y = 4
    pill_w = tw + 2 * pad_x
    pill_h = th + baseline + 2 * pad_y

    pill_x1 = max(0, min(w - pill_w, x1))
    pill_y1 = y1 - pill_h - 2
    if pill_y1 < 0:
        pill_y1 = min(max(0, h - pill_h), y1 + 2)
    pill_x2 = min(w - 1, pill_x1 + pill_w)
    pill_y2 = min(h - 1, pill_y1 + pill_h)

    cv2.rectangle(img, (pill_x1, pill_y1), (pill_x2, pill_y2), color_bgr, thickness=-1)
    text_org = (pill_x1 + pad_x, pill_y2 - baseline - pad_y)
    cv2.putText(
        img,
        label_text,
        text_org,
        font,
        font_scale,
        (15, 15, 18),
        text_thickness,
        cv2.LINE_AA,
    )


def get_annotated_frame(
    video_path: str,
    timestamp_sec: float,
    active_categories: Set[str],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    fps: Optional[float] = None,
) -> np.ndarray:
    """Seek to timestamp_sec, draw corner-accented boxes for active_categories, and return RGB uint8 frame."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video file: {video_path}")

    try:
        stream_fps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if stream_fps <= 0.0:
            stream_fps = 30.0

        ts = max(0.0, float(timestamp_sec))
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ret, frame = cap.read()
        if not ret or frame is None:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
                ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to read frame at {ts:.2f}s from {video_path}")

        frame_idx = int(round(ts * stream_fps))
        max_delta = max(1, int(round(stream_fps * 1.5)))
        raw_dets = _resolve_frame_detections(frame_idx, detections_by_frame, max_delta)

        normalized_active = {str(c).strip().lower() for c in active_categories if str(c).strip()}
        annotated = frame.copy()
        for det in raw_dets:
            label = str(det.get("class_label", "")).strip().lower()
            if label not in normalized_active:
                continue
            bbox = det.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            score = float(det.get("score", 0.0))
            color_bgr = get_category_color_bgr(label)
            _draw_corner_box(
                annotated,
                bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                color_bgr=color_bgr,
                label_text=f"{label} ({score:.2f})",
            )

        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
