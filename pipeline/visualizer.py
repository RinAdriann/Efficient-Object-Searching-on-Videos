import bisect
import functools
import hashlib
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from pipeline.utils import box_center_similarity, box_iou

HIGH_CONTRAST_HEX_PALETTE: Tuple[str, ...] = (
    "#34D399",  # emerald
    "#F87171",  # coral red
    "#60A5FA",  # sky blue
    "#FBBF24",  # amber
    "#A78BFA",  # violet
    "#2DD4BF",  # teal
)


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    raw = hex_color.lstrip("#")
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return (b, g, r)


@functools.lru_cache(maxsize=256)
def get_category_color_hex(class_label: str) -> str:
    """Return a deterministic high-contrast hex color for a given class label."""
    normalized = str(class_label).strip().lower()
    digest = hashlib.md5(normalized.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % len(HIGH_CONTRAST_HEX_PALETTE)
    return HIGH_CONTRAST_HEX_PALETTE[idx]


@functools.lru_cache(maxsize=256)
def get_category_color_bgr(class_label: str) -> Tuple[int, int, int]:
    """Return a deterministic high-contrast BGR tuple for OpenCV drawing."""
    return _hex_to_bgr(get_category_color_hex(class_label))


def _resolve_frame_detections_fast(
    frame_idx: int,
    sorted_keys: List[int],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    max_frame_delta: int,
) -> List[Dict[str, Any]]:
    """O(log K) nearest-keyframe lookup matching _resolve_frame_detections semantics."""
    if not sorted_keys:
        return []
    pos = bisect.bisect_left(sorted_keys, frame_idx)
    best_key: Optional[int] = None
    best_dist = max_frame_delta + 1
    for cand_pos in (pos - 1, pos):
        if 0 <= cand_pos < len(sorted_keys):
            k = sorted_keys[cand_pos]
            dist = abs(k - frame_idx)
            if dist < best_dist:
                best_dist = dist
                best_key = k
    if best_key is not None and best_dist <= max_frame_delta:
        return detections_by_frame[best_key]
    return []


def _interpolate_frame_detections(
    frame_idx: int,
    sorted_keys: List[int],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    max_frame_delta: int,
) -> List[Dict[str, Any]]:
    """Linearly interpolate same-class boxes between surrounding keyframes to reduce ghosting."""
    if not sorted_keys:
        return []
    if frame_idx in detections_by_frame:
        return detections_by_frame[frame_idx]

    hold_delta = max(1, max_frame_delta // 3)
    pos = bisect.bisect_left(sorted_keys, frame_idx)
    prev_key = sorted_keys[pos - 1] if pos > 0 else None
    next_key = sorted_keys[pos] if pos < len(sorted_keys) else None

    can_interp = (
        prev_key is not None
        and next_key is not None
        and next_key > prev_key
        and (frame_idx - prev_key) <= max_frame_delta
        and (next_key - frame_idx) <= max_frame_delta
    )
    if not can_interp:
        return _resolve_frame_detections_fast(frame_idx, sorted_keys, detections_by_frame, hold_delta)

    assert prev_key is not None and next_key is not None
    t = float(frame_idx - prev_key) / float(next_key - prev_key)
    prev_dets = detections_by_frame[prev_key]
    next_dets = detections_by_frame[next_key]

    by_cls_prev: Dict[str, List[Dict[str, Any]]] = {}
    by_cls_next: Dict[str, List[Dict[str, Any]]] = {}
    for d in prev_dets:
        by_cls_prev.setdefault(str(d.get("class_label", "")).strip().lower(), []).append(d)
    for d in next_dets:
        by_cls_next.setdefault(str(d.get("class_label", "")).strip().lower(), []).append(d)

    out: List[Dict[str, Any]] = []
    all_classes = set(by_cls_prev.keys()) | set(by_cls_next.keys())
    for cls_lbl in all_classes:
        p_list = by_cls_prev.get(cls_lbl, [])
        n_list = by_cls_next.get(cls_lbl, [])
        candidates: List[Tuple[float, int, int]] = []
        for pi, pd in enumerate(p_list):
            pb = pd.get("bbox")
            if not pb or len(pb) < 4:
                continue
            pbox = (float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3]))
            for ni, nd in enumerate(n_list):
                nb = nd.get("bbox")
                if not nb or len(nb) < 4:
                    continue
                nbox = (float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3]))
                iou = box_iou(pbox, nbox)
                csim = box_center_similarity(pbox, nbox, dt=0.0)
                if iou >= 0.15 or csim >= 0.45:
                    candidates.append((max(iou, csim), pi, ni))
        candidates.sort(key=lambda item: item[0], reverse=True)
        used_p: set[int] = set()
        used_n: set[int] = set()
        for _, pi, ni in candidates:
            if pi in used_p or ni in used_n:
                continue
            used_p.add(pi)
            used_n.add(ni)
            pd, nd = p_list[pi], n_list[ni]
            pb, nb = pd["bbox"], nd["bbox"]
            interp_box = [
                int(round((1.0 - t) * float(pb[k]) + t * float(nb[k])))
                for k in range(4)
            ]
            interp_score = (1.0 - t) * float(pd.get("score", 0.0)) + t * float(nd.get("score", 0.0))
            out.append({"class_label": cls_lbl, "bbox": interp_box, "score": interp_score})

        if (frame_idx - prev_key) <= hold_delta:
            for pi, pd in enumerate(p_list):
                if pi not in used_p:
                    out.append(pd)
        if (next_key - frame_idx) <= hold_delta:
            for ni, nd in enumerate(n_list):
                if ni not in used_n:
                    out.append(nd)
    return out


def _find_ffmpeg_exe() -> str:
    """Locate a working ffmpeg executable on PATH or via imageio_ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg is required for smooth H.264 annotated video playback, "
            "but neither PATH ffmpeg nor imageio_ffmpeg is available."
        ) from exc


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


def _draw_clean_box(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color_bgr: Tuple[int, int, int],
    label_text: str,
    show_label: bool = True,
) -> None:
    """Draw a clean 2px rectangular box with an optional filled top pill label."""
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w - 1, int(bbox[2])))
    y2 = max(y1 + 1, min(h - 1, int(bbox[3])))

    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, thickness=2, lineType=cv2.LINE_AA)

    if not show_label:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.58, min(w, h) / 960.0))
    text_thickness = 1
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thickness)
    pad_x = 6
    pad_y = 4
    pill_w = tw + 2 * pad_x
    pill_h = th + baseline + 2 * pad_y

    pill_x1 = max(0, min(w - pill_w, x1))
    pill_y1 = y1 - pill_h - 3
    if pill_y1 < 0:
        pill_y1 = min(max(0, h - pill_h), y1 + 3)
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
        (12, 16, 18),
        text_thickness,
        cv2.LINE_AA,
    )


def _draw_hud_badge(img: np.ndarray, hud_text: str) -> None:
    """Draw a dark translucent top-left HUD pill with an emerald indicator dot."""
    text = str(hud_text).strip()
    if not text:
        return
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.56, min(w, h) / 980.0))
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x1, y1 = 14, 14
    dot_r = max(3, int(round(th * 0.34)))
    pad_x = 10
    pad_y = 6
    gap = 8
    pill_w = pad_x + dot_r * 2 + gap + tw + pad_x
    pill_h = th + baseline + 2 * pad_y
    x2 = min(w - 1, x1 + pill_w)
    y2 = min(h - 1, y1 + pill_h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    bg = np.full_like(roi, (16, 19, 20))
    cv2.addWeighted(bg, 0.80, roi, 0.20, 0.0, roi)
    cv2.rectangle(img, (x1, y1), (x2, y2), (56, 62, 64), thickness=1, lineType=cv2.LINE_AA)

    dot_cx = x1 + pad_x + dot_r
    dot_cy = (y1 + y2) // 2
    cv2.circle(img, (dot_cx, dot_cy), dot_r, (129, 185, 16), thickness=-1, lineType=cv2.LINE_AA)

    text_org = (dot_cx + dot_r + gap, y2 - baseline - pad_y)
    cv2.putText(
        img,
        text,
        text_org,
        font,
        font_scale,
        (235, 240, 244),
        thickness,
        cv2.LINE_AA,
    )


def get_annotated_frame(
    video_path: str,
    timestamp_sec: float,
    active_categories: Set[str],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    fps: Optional[float] = None,
    show_boxes: bool = True,
    show_labels: bool = True,
    box_style: str = "corner",
    hud_text: Optional[str] = None,
) -> np.ndarray:
    """Seek to timestamp_sec, optionally draw detection boxes & HUD badge, and return RGB uint8 frame."""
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

        annotated = frame.copy()
        if show_boxes:
            frame_idx = int(round(ts * stream_fps))
            max_delta = max(1, int(round(stream_fps * 1.5)))
            sorted_keys = sorted(int(k) for k in detections_by_frame.keys())
            raw_dets = _resolve_frame_detections_fast(
                frame_idx, sorted_keys, detections_by_frame, max_delta
            )

            normalized_active = {str(c).strip().lower() for c in active_categories if str(c).strip()}
            use_clean = str(box_style).strip().lower() == "clean"
            for det in raw_dets:
                label = str(det.get("class_label", "")).strip().lower()
                if label not in normalized_active:
                    continue
                bbox = det.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue
                score = float(det.get("score", 0.0))
                color_bgr = get_category_color_bgr(label)
                box_xyxy = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                if use_clean:
                    _draw_clean_box(
                        annotated,
                        bbox=box_xyxy,
                        color_bgr=color_bgr,
                        label_text=f"{label} {int(round(score * 100))}%",
                        show_label=show_labels,
                    )
                else:
                    _draw_corner_box(
                        annotated,
                        bbox=box_xyxy,
                        color_bgr=color_bgr,
                        label_text=f"{label} ({score:.2f})",
                    )

        if hud_text:
            _draw_hud_badge(annotated, hud_text)

        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def render_annotated_video(
    video_path: str,
    output_path: str,
    active_categories: Set[str],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    fps: Optional[float] = None,
    show_boxes: bool = True,
    show_labels: bool = True,
    box_style: str = "clean",
    max_width: int = 1280,
    interpolate_boxes: bool = True,
) -> str:
    """Render a smooth browser-playable H.264 MP4 with detection overlays baked in."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")

    ffmpeg_exe = _find_ffmpeg_exe()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video file: {video_path}")

    proc: Optional[subprocess.Popen[bytes]] = None
    try:
        stream_fps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if stream_fps <= 0.0:
            stream_fps = 25.0

        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if src_w <= 0 or src_h <= 0:
            ok_probe, first_frame = cap.read()
            if not ok_probe or first_frame is None:
                raise RuntimeError(f"Could not read any frames from {video_path}")
            src_h, src_w = first_frame.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        scale = min(1.0, float(max_width) / float(src_w)) if max_width > 0 else 1.0
        out_w = max(2, int(src_w * scale) & ~1)
        out_h = max(2, int(src_h * scale) & ~1)
        sx = float(out_w) / float(src_w)
        sy = float(out_h) / float(src_h)
        need_resize = (out_w != src_w) or (out_h != src_h)

        normalized_active = {str(c).strip().lower() for c in active_categories if str(c).strip()}
        sorted_keys = sorted(int(k) for k in detections_by_frame.keys())
        max_delta = max(1, int(round(stream_fps * 1.5)))
        use_clean = str(box_style).strip().lower() == "clean"

        # Fast-path: no boxes to draw, let ffmpeg transcode & preserve audio directly
        if not show_boxes or not normalized_active or not sorted_keys:
            cap.release()
            cmd_fast = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                f"scale={out_w}:{out_h}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
            res = subprocess.run(cmd_fast, capture_output=True, text=True)
            if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError(
                    f"ffmpeg failed to transcode video (rc={res.returncode}): {res.stderr.strip()}"
                )
            tmp_path.replace(out_path)
            return str(out_path)

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{stream_fps:.6f}",
            "-i",
            "-",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if need_resize:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if show_boxes and normalized_active and sorted_keys:
                if interpolate_boxes:
                    raw_dets = _interpolate_frame_detections(
                        frame_idx, sorted_keys, detections_by_frame, max_delta
                    )
                else:
                    raw_dets = _resolve_frame_detections_fast(
                        frame_idx, sorted_keys, detections_by_frame, max_delta
                    )
                for det in raw_dets:
                    label = str(det.get("class_label", "")).strip().lower()
                    if label not in normalized_active:
                        continue
                    bbox = det.get("bbox")
                    if not bbox or len(bbox) < 4:
                        continue
                    score = float(det.get("score", 0.0))
                    color_bgr = get_category_color_bgr(label)
                    box_xyxy = (
                        int(round(float(bbox[0]) * sx)),
                        int(round(float(bbox[1]) * sy)),
                        int(round(float(bbox[2]) * sx)),
                        int(round(float(bbox[3]) * sy)),
                    )
                    if use_clean:
                        _draw_clean_box(
                            frame,
                            bbox=box_xyxy,
                            color_bgr=color_bgr,
                            label_text=f"{label} {int(round(score * 100))}%",
                            show_label=show_labels,
                        )
                    else:
                        _draw_corner_box(
                            frame,
                            bbox=box_xyxy,
                            color_bgr=color_bgr,
                            label_text=f"{label} ({score:.2f})",
                        )

            try:
                proc.stdin.write(
                    memoryview(frame if frame.flags.c_contiguous else np.ascontiguousarray(frame))
                )
            except BrokenPipeError:
                break
            frame_idx += 1

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(
                f"ffmpeg failed to render annotated video (rc={rc}): {stderr_out.strip()}"
            )
        tmp_path.replace(out_path)
        return str(out_path)
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        cap.release()
