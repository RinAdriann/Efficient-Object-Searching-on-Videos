from __future__ import annotations

import base64
import gc
import hashlib
import html
import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

try:
    import torch as _torch

    _torch.classes.__path__ = []
except Exception:
    pass

from config import PipelineConfig
from evaluation.registry import REGIME_QUERIES
from pipeline.detector import build_detector, detect_keyframe_stream
from pipeline.indexer import build_and_save_index
from pipeline.ingest import stream_keyframe_batches
from pipeline.retriever import TextEncoder, TwoStageRetriever
from pipeline.temporal import build_temporal_intervals
from pipeline.utils import safe_slug
from pipeline.visualizer import (
    get_category_color_hex,
    render_annotated_video,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Object Sense",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UI_SETTINGS_PATH = Path("storage/ui_settings.json")
UPLOADS_DIR = Path("storage/uploads")
PREVIEWS_DIR = Path("storage/previews")
PROFILE_OPTIONS = ["Normal (GPU / Colab T4 API)", "Full CPU (ONNX Optimized)"]
PROFILE_TO_KEY = {
    "Normal (GPU / Colab T4 API)": "normal",
    "Full CPU (ONNX Optimized)": "cpu",
}
KEY_TO_PROFILE_IDX = {"normal": 0, "cpu": 1}
UPLOAD_TYPES = ["mp4", "mov", "avi", "mkv", "mpeg4"]

INDEX_LABEL_MAP = {
    "IndexIVFSQ8": "IVF-SQ8",
    "IndexIVFPQ": "IVF-PQ",
    "OPQ+IndexIVFPQ": "OPQ-IVF-PQ",
    "IndexIVFFlat": "IVF-Flat",
    "IndexFlatIP": "Flat-IP",
}


# ---------------------------------------------------------------------------
# Settings & Windows-Safe Retriever Registry
# ---------------------------------------------------------------------------
def _load_ui_settings() -> Dict[str, Any]:
    if UI_SETTINGS_PATH.exists():
        try:
            data = json.loads(UI_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logger.warning("Failed to load UI settings from %s: %s", UI_SETTINGS_PATH, exc)
    return {}


def _save_ui_settings(data: Dict[str, Any]) -> None:
    try:
        UI_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to save UI settings to %s: %s", UI_SETTINGS_PATH, exc)


@st.cache_resource
def _get_retriever_registry() -> Dict[str, TwoStageRetriever]:
    return {}


@st.cache_resource
def load_cached_text_encoder(colab_url: str, embed_dim: int) -> TextEncoder:
    cfg = PipelineConfig(colab_url=colab_url, embed_dim=embed_dim)
    return TextEncoder(cfg)


@st.cache_resource
def load_cached_retriever(
    index_dir: str,
    mtime_token: float,
    colab_url: str,
    nprobe: int,
    embed_dim: int,
) -> TwoStageRetriever:
    _ = mtime_token
    cfg = PipelineConfig(
        index_dir=index_dir,
        colab_url=colab_url,
        nprobe=nprobe,
        embed_dim=embed_dim,
    )
    encoder = load_cached_text_encoder(colab_url, embed_dim)
    ret = TwoStageRetriever(cfg, index_dir=index_dir, text_encoder=encoder.encode)
    registry = _get_retriever_registry()
    registry[f"{index_dir}:{mtime_token}"] = ret
    return ret


def _release_all_retrievers(target_index_dir: Optional[str] = None) -> None:
    """Close open memmap handles for target_index_dir (or all) without evicting the cached CLIP model."""
    try:
        registry = _get_retriever_registry()
        target_prefix = f"{target_index_dir}:" if target_index_dir is not None else None
        for key in list(registry.keys()):
            if target_prefix is not None and not key.startswith(target_prefix):
                continue
            ret = registry.pop(key, None)
            if ret is not None:
                try:
                    ret.close()
                except Exception as exc:
                    logger.warning("Failed to close retriever handle %s: %s", key, exc)
    except Exception as exc:
        logger.warning("Error releasing retriever handles: %s", exc)
    gc.collect()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _format_mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _persist_uploaded_video(uploaded_file: Any) -> Tuple[str, str, str]:
    """Write uploaded bytes to storage/uploads/ deduplicated by SHA-256 prefix."""
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    orig_name = str(uploaded_file.name)
    src_path = Path(orig_name)
    ext = src_path.suffix.lower() or ".mp4"
    slug = f"{safe_slug(src_path.stem, lowercase=False)}_{digest}"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"{slug}{ext}"
    if not dest.exists() or dest.stat().st_size != len(raw_bytes):
        dest.write_bytes(raw_bytes)
    return str(dest), slug, orig_name


def _get_video_duration_fps(video_path: str) -> Tuple[float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return 30.0, 25.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 25.0
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        dur = (frames / fps) if frames > 0.0 else 30.0
        return max(0.1, dur), fps
    finally:
        cap.release()


def _index_exists(index_dir: Path) -> bool:
    return (index_dir / "faiss.index").exists() and (
        (index_dir / "metadata.json").exists() or (index_dir / "metadata.pkl").exists()
    )


def _index_mtime_token(index_dir: Path) -> float:
    faiss_file = index_dir / "faiss.index"
    return faiss_file.stat().st_mtime if faiss_file.exists() else 0.0


def _format_index_type(raw_type: Optional[str]) -> str:
    if not raw_type:
        return "—"
    return INDEX_LABEL_MAP.get(str(raw_type), str(raw_type))


def _estimate_hit_count(
    class_label: str,
    t_start: float,
    t_end: float,
    fps: float,
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
) -> int:
    if not detections_by_frame:
        return 1
    safe_fps = max(fps, 1e-3)
    count = 0
    for f_idx, dets in detections_by_frame.items():
        t_f = float(f_idx) / safe_fps
        if (t_start - 0.15) <= t_f <= (t_end + 0.15):
            for det in dets:
                if str(det.get("class_label", "")).strip().lower() == class_label:
                    count += 1
                    break
    return max(1, count)


def _build_interval_cards(
    metadata: Dict[int, Dict[str, Any]],
    detections_by_frame: Dict[int, List[Dict[str, Any]]],
    fps: float,
    duration_sec: float,
) -> List[Dict[str, Any]]:
    if not metadata:
        return []
    safe_fps = max(fps, 1e-3)
    raw_items = sorted(metadata.items(), key=lambda kv: (float(kv[1].get("t_start", 0.0)), int(kv[0])))

    class_totals: Dict[str, int] = {}
    for _, meta in raw_items:
        lbl = str(meta.get("class_label", "")).strip().lower() or "object"
        class_totals[lbl] = class_totals.get(lbl, 0) + 1

    class_seen: Dict[str, int] = {}
    cards: List[Dict[str, Any]] = []
    for vec_id, meta in raw_items:
        lbl = str(meta.get("class_label", "")).strip().lower() or "object"
        class_seen[lbl] = class_seen.get(lbl, 0) + 1
        title_base = lbl.title()
        display = f"{title_base} #{class_seen[lbl]}" if class_totals[lbl] > 1 else title_base

        t_start = float(meta.get("t_start", 0.0))
        t_end = float(meta.get("t_end", t_start))
        conf = float(meta.get("s", 0.0))

        raw_hits = meta.get("hit_count")
        if raw_hits is not None:
            hit_count = max(1, int(raw_hits))
        else:
            hit_count = _estimate_hit_count(lbl, t_start, t_end, safe_fps, detections_by_frame)

        peak_frame_idx = meta.get("peak_frame_idx")
        if peak_frame_idx is not None:
            peak_ts = max(0.0, min(duration_sec, float(peak_frame_idx) / safe_fps))
        else:
            peak_ts = max(0.0, min(duration_sec, t_start))

        cards.append(
            {
                "vec_id": int(vec_id),
                "class_label": lbl,
                "display": display,
                "confidence": conf,
                "hit_count": hit_count,
                "t_start": t_start,
                "t_end": t_end,
                "peak_ts": peak_ts,
                "p_thumb": str(meta.get("p_thumb", "")),
                "color": get_category_color_hex(lbl),
            }
        )
    return cards


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "seguiemj.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


@st.cache_data(show_spinner=False, max_entries=256)
def _build_thumbnail_data_uri(
    p_thumb: str,
    video_path: str,
    timestamp_sec: float,
    badge_text: str,
    thumb_mtime: float,
) -> str:
    """Return base64 JPEG data URI with a dark bottom-right MM:SS badge baked in."""
    _ = thumb_mtime
    target_w, target_h = 384, 216
    img: Optional[Image.Image] = None

    if p_thumb and Path(p_thumb).exists():
        try:
            img = Image.open(p_thumb).convert("RGB")
        except Exception:
            img = None

    if img is None and video_path and Path(video_path).exists():
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp_sec)) * 1000.0)
                ok, frame = cap.read()
                if ok and frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
            finally:
                cap.release()

    if img is None:
        img = Image.new("RGB", (target_w, target_h), (14, 17, 18))
    else:
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(img, "RGBA")
    # Subtle dark bottom gradient so the badge always pops
    draw.rectangle([0, target_h - 46, target_w, target_h], fill=(8, 10, 11, 90))

    font = _load_font(15)
    bbox = draw.textbbox((0, 0), badge_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    bx2 = target_w - 10
    by2 = target_h - 10
    bx1 = bx2 - tw - 2 * pad_x
    by1 = by2 - th - 2 * pad_y
    draw.rounded_rectangle(
        [bx1, by1, bx2, by2],
        radius=6,
        fill=(10, 12, 13, 225),
        outline=(64, 72, 74, 220),
        width=1,
    )
    draw.text((bx1 + pad_x, by1 + pad_y - bbox[1]), badge_text, font=font, fill=(240, 244, 246, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _run_offline_indexing(
    video_path: str,
    video_slug: str,
    cfg: PipelineConfig,
    text_enc: TextEncoder,
    progress_bar: Any,
) -> None:
    target_index_dir = Path(cfg.index_dir) / video_slug
    target_thumb_dir = Path(cfg.thumbnails_dir) / video_slug
    _release_all_retrievers(str(target_index_dir))

    t0 = time.perf_counter()
    progress_bar.progress(0.05, text="Starting adaptive keyframe ingestion...")

    stream = stream_keyframe_batches(video_path, cfg)

    def _on_batch(batch_num: int, total_kf: int) -> None:
        pct = min(0.75, 0.08 + 0.05 * batch_num)
        progress_bar.progress(pct, text=f"Detected batch {batch_num} ({total_kf} keyframes)...")

    use_clip = text_enc.backend == "open_clip"
    unique_vocab = (
        list(dict.fromkeys(q for qs in REGIME_QUERIES.values() for q in qs))
        if str(cfg.yolo_model).strip().lower().startswith("yoloe-")
        else None
    )

    with build_detector(
        cfg,
        text_encoder=text_enc.encode if use_clip else None,
        vocabulary=unique_vocab,
    ) as detector:
        workers = 1 if cfg.backend == "yolo" else cfg.prefetch_workers
        frame_detections = detect_keyframe_stream(
            stream,
            detector,
            prefetch_workers=workers,
            keep_frames=cfg.save_thumbnails or (use_clip and cfg.use_clip_crop_embeddings),
            compress_frames=True,
            on_batch_done=_on_batch,
            cfg=cfg,
        )

    stats = stream.stats
    if stats is None:
        raise RuntimeError("Ingestion did not produce IngestStats.")

    progress_bar.progress(0.84, text="Merging temporal intervals & encoding crops...")
    intervals, dets_by_frame = build_temporal_intervals(
        frame_detections=frame_detections,
        video_id=stats.video_id,
        fps=stats.fps,
        cfg=cfg,
        thumbnails_dir=str(target_thumb_dir),
        crop_encoder=text_enc.encode_image_crops if use_clip else None,
        label_encoder=text_enc.encode if use_clip else None,
    )

    progress_bar.progress(0.94, text="Writing Faiss + memmap index...")
    elapsed_sec = max(time.perf_counter() - t0, 1e-6)
    extra_stats = {
        "processing_time_sec": round(elapsed_sec, 4),
        "fps_effective": round(stats.total_frames / elapsed_sec, 2),
        "skimming_ratio": round(stats.duration_sec / elapsed_sec, 2),
        "profile": cfg.profile,
        "detector": (
            (
                Path(cfg.yolo_model).name
                if str(cfg.yolo_model).lower().endswith(".onnx")
                else f"{cfg.yolo_model} ({'ONNX' if cfg.yolo_use_onnx else 'PT'})"
            )
            if cfg.backend == "yolo"
            else cfg.backend
        ),
    }
    build_and_save_index(
        intervals=intervals,
        detections_by_frame=dets_by_frame,
        ingest_stats=stats,
        cfg=cfg,
        output_dir=str(target_index_dir),
        extra_stats=extra_stats,
    )
    progress_bar.progress(1.0, text=f"Indexed {len(intervals)} intervals.")


def _discover_local_models(models_dir: Path, profile_key: str) -> List[str]:
    """Return sorted local model filenames from models_dir, preferring .onnx on cpu and .pt on normal."""
    pt_files: List[str] = []
    onnx_files: List[str] = []
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext == ".onnx":
                onnx_files.append(entry.name)
            elif ext == ".pt":
                pt_files.append(entry.name)
    if profile_key == "cpu":
        return onnx_files or pt_files or ["yolo26s.onnx"]
    return pt_files or onnx_files or ["yolo26s.pt"]


# ---------------------------------------------------------------------------
# Global Dark Obsidian + Emerald CSS
# ---------------------------------------------------------------------------
def _inject_global_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-canvas: #0D0F0F;
            --bg-surface: #141717;
            --bg-surface-2: #191D1D;
            --bg-input: #0F1212;
            --border-subtle: #232828;
            --border-strong: #323939;
            --text-primary: #F3F4F6;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
            --emerald: #10B981;
            --emerald-hover: #059669;
            --emerald-soft: #34D399;
            --sky: #60A5FA;

            --gap-xs: clamp(0.5rem, 0.7vw, 0.75rem);
            --gap-sm: clamp(0.85rem, 1.1vw, 1.15rem);
            --gap-md: clamp(1.25rem, 1.75vw, 1.75rem);
            --gap-lg: clamp(1.5rem, 2.3vw, 2.35rem);
            --pad-card: clamp(1.2rem, 1.65vw, 1.55rem);
        }

        html, body, .stApp {
            background-color: var(--bg-canvas) !important;
            color: var(--text-primary) !important;
        }

        /* Keep header transparent without blocking sidebar open/close controls */
        [data-testid="stHeader"] {
            background: transparent !important;
            pointer-events: none !important;
            z-index: 999990 !important;
        }
        [data-testid="stHeader"] > div,
        [data-testid="stHeader"] button,
        [data-testid="stToolbar"] {
            pointer-events: auto !important;
        }
        [data-testid="stToolbar"] {
            right: 0.9rem !important;
        }
        #MainMenu, footer {
            visibility: hidden !important;
        }

        /* Let Streamlit toggle collapsed '>' visibility naturally; keep '<' visible when open */
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarCollapseButton"] {
            visibility: visible !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
            opacity: 1 !important;
            background-color: #1A1F1F !important;
            border: 1px solid #323939 !important;
            border-radius: 8px !important;
            color: #F3F4F6 !important;
            min-width: 2.15rem !important;
            min-height: 2.15rem !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35) !important;
        }
        [data-testid="stSidebarCollapsedControl"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="collapsedControl"] button:hover {
            border-color: var(--emerald) !important;
            background-color: #212A28 !important;
        }
        [data-testid="stSidebarCollapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] svg {
            fill: #F3F4F6 !important;
            color: #F3F4F6 !important;
            opacity: 1 !important;
        }

        .block-container {
            width: 100% !important;
            max-width: 1480px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            padding: clamp(3.6rem, 5vh, 4.2rem) clamp(1.5rem, 3vw, 2.75rem) clamp(2rem, 4vh, 2.75rem) !important;
            box-sizing: border-box !important;
        }

        /* Sidebar styling & dynamic collapse footprint */
        [data-testid="stSidebar"] {
            background-color: var(--bg-surface) !important;
            transition: transform 240ms ease, min-width 240ms ease, max-width 240ms ease, width 240ms ease !important;
        }
        [data-testid="stSidebar"][aria-expanded="true"] {
            border-right: 1px solid var(--border-subtle) !important;
            min-width: 270px !important;
            max-width: 315px !important;
        }
        [data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 0 !important;
            max-width: 0 !important;
            width: 0 !important;
            border-right: none !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        [data-testid="stSidebarCollapsedControl"] {
            top: 0.85rem !important;
            left: 1.1rem !important;
            z-index: 999995 !important;
        }
        [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        [data-testid="stSidebarUserContent"] {
            padding: 0.75rem 1.35rem 2rem 1.35rem !important;
        }
        [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
            gap: 1rem !important;
        }

        /* Primary emerald buttons */
        button[kind="primary"],
        button[data-testid="baseButton-primary"] {
            background-color: var(--emerald) !important;
            border: 1px solid var(--emerald) !important;
            color: #06281E !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            min-height: 2.45rem !important;
            white-space: nowrap !important;
        }
        button[kind="primary"]:hover,
        button[data-testid="baseButton-primary"]:hover {
            background-color: var(--emerald-hover) !important;
            border-color: var(--emerald-hover) !important;
            color: #031912 !important;
        }
        button[kind="primary"]:disabled,
        button[data-testid="baseButton-primary"]:disabled {
            background-color: #163029 !important;
            border-color: #1D3E35 !important;
            color: #4B7A6C !important;
            opacity: 0.85 !important;
        }

        /* Secondary dark buttons & popovers */
        button[kind="secondary"],
        button[data-testid="baseButton-secondary"],
        [data-testid="stPopover"] > button {
            background-color: var(--bg-surface-2) !important;
            border: 1px solid var(--border-strong) !important;
            color: var(--text-primary) !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            min-height: 2.45rem !important;
            white-space: nowrap !important;
        }
        button[kind="secondary"]:hover,
        button[data-testid="baseButton-secondary"]:hover,
        [data-testid="stPopover"] > button:hover {
            border-color: var(--emerald) !important;
            background-color: #1E2424 !important;
        }

        /* Inputs (single BaseWeb border, matching button height) */
        [data-testid="stTextInput"] > label:empty,
        [data-testid="stTextInput"] [data-testid="stWidgetLabel"] {
            display: none !important;
        }
        [data-testid="stTextInput"] [data-baseweb="input"],
        [data-testid="stTextInput"] [data-baseweb="base-input"] {
            background-color: var(--bg-input) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 8px !important;
            height: 2.45rem !important;
            min-height: 2.45rem !important;
            box-sizing: border-box !important;
        }
        [data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
            border-color: var(--emerald) !important;
            box-shadow: 0 0 0 1px var(--emerald) !important;
        }
        [data-testid="stTextInput"] input {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: var(--text-primary) !important;
            height: 100% !important;
            min-height: unset !important;
            padding: 0 0.75rem !important;
        }

        /* Checkboxes & toggles */
        [data-testid="stCheckbox"],
        [data-testid="stToggle"] {
            min-height: 2.25rem !important;
            display: flex !important;
            align-items: center !important;
            margin: 0 !important;
        }
        [data-testid="stCheckbox"] label span,
        [data-testid="stToggle"] label span {
            color: var(--text-secondary) !important;
            font-size: 0.86rem !important;
            white-space: nowrap !important;
        }
        .st-key-grid_view {
            display: flex !important;
            justify-content: flex-end !important;
        }

        /* Remove stray vertical margins inside aligned horizontal rows */
        .st-key-result_nav [data-testid="stMarkdownContainer"] p,
        .st-key-upload_card [data-testid="stMarkdownContainer"] p,
        .st-key-overlay_bar [data-testid="stMarkdownContainer"] p,
        .st-key-objects_panel [data-testid="stMarkdownContainer"] p {
            margin: 0 !important;
        }

        /* Top navbars */
        .os-navbar-upload {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem 1.5rem;
            padding: 0.5rem 0.35rem 1.25rem 0.35rem;
            border-bottom: 1px solid var(--border-subtle);
            margin-bottom: clamp(2.25rem, 6.5vh, 4.5rem);
        }
        .os-brand {
            font-size: clamp(1.25rem, 1.5vw, 1.5rem);
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
        }
        .os-nav-sub {
            font-size: clamp(0.86rem, 0.96vw, 0.96rem);
            color: var(--text-secondary);
        }
        .st-key-result_nav {
            padding: 0 0.25rem 1.05rem 0.25rem !important;
            border-bottom: 1px solid var(--border-subtle) !important;
            margin-bottom: clamp(1.35rem, 2.2vh, 1.8rem) !important;
        }
        .os-result-filename {
            display: flex;
            align-items: center;
            height: 2.45rem;
            padding-left: 1rem;
            border-left: 1px solid var(--border-subtle);
            color: var(--text-primary);
            font-size: clamp(0.92rem, 1.05vw, 1.02rem);
            font-weight: 500;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .os-result-brand {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            height: 2.45rem;
            font-size: clamp(1.2rem, 1.45vw, 1.45rem);
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
        }

        /* Upload Screen centered dynamic card */
        .st-key-upload_card {
            width: min(580px, 100%) !important;
            margin: 0 auto !important;
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            padding: clamp(1.75rem, 2.8vw, 2.35rem) !important;
            gap: 1.45rem !important;
            box-sizing: border-box !important;
        }
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {
            background-color: #0F1212 !important;
            border: 1.5px dashed #323838 !important;
            border-radius: 12px !important;
            min-height: clamp(230px, 29vh, 285px) !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 1.45rem !important;
            padding: clamp(2rem, 3.5vh, 2.75rem) clamp(1.5rem, 2.5vw, 2.25rem) !important;
        }
        [data-testid="stFileUploader"] section:hover,
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--emerald) !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 1.05rem !important;
            margin: 0 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div:last-child {
            display: flex !important;
            flex-direction: column !important;
            gap: 0.35rem !important;
            line-height: 1.45 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] svg {
            color: var(--emerald) !important;
            fill: var(--emerald) !important;
            background: #1A2321 !important;
            padding: 10px !important;
            border-radius: 10px !important;
            width: 48px !important;
            height: 48px !important;
            flex-shrink: 0 !important;
        }
        [data-testid="stFileUploader"] section button {
            background-color: #252A2A !important;
            border: 1px solid #3A4242 !important;
            color: var(--text-primary) !important;
            border-radius: 8px !important;
            margin-top: 0.2rem !important;
            padding: 0.5rem 1.35rem !important;
            font-size: 0.88rem !important;
        }
        /* Hide default redundant uploaded file list chip below dropzone */
        [data-testid="stFileUploader"] ul,
        [data-testid="stFileUploaderFile"] {
            display: none !important;
        }
        .st-key-os_analyze_btn button {
            min-height: 2.8rem !important;
            border-radius: 9px !important;
        }

        .os-selected-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: var(--gap-sm);
            background-color: #1B2020;
            border: 1px solid var(--border-strong);
            border-radius: 10px;
            padding: 0.85rem 1.15rem;
            font-size: 0.9rem;
        }
        .os-selected-left {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-width: 0;
        }
        .os-selected-tag {
            color: var(--text-secondary);
            white-space: nowrap;
        }
        .os-selected-name {
            color: var(--text-primary);
            font-weight: 600;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .os-selected-dur {
            color: var(--text-secondary);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .os-cache-badge {
            display: inline-block;
            font-size: 0.78rem;
            color: var(--emerald-soft);
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.30);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
        }
        .os-ready-text {
            color: var(--emerald-soft);
            font-size: 0.9rem;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            min-height: 2.8rem;
        }
        .os-ready-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--emerald);
            flex-shrink: 0;
        }
        .os-ready-empty {
            min-height: 2.8rem;
        }

        /* 4-card KPI grid — clean 4 -> 2 -> 1 breakpoints (never 3+1) */
        .os-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: clamp(0.85rem, 1.3vw, 1.25rem);
            margin-bottom: clamp(1.2rem, 2vh, 1.65rem);
        }
        @media (max-width: 960px) {
            .os-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 520px) {
            .os-kpi-grid {
                grid-template-columns: 1fr;
            }
        }
        .os-kpi-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            min-height: 98px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.65rem;
            box-sizing: border-box;
        }
        .os-kpi-label {
            font-size: clamp(0.68rem, 0.78vw, 0.75rem);
            font-weight: 600;
            letter-spacing: 0.055em;
            text-transform: uppercase;
            color: var(--text-secondary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .os-kpi-bottom {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: var(--gap-xs);
        }
        .os-kpi-val {
            font-size: clamp(1.3rem, 1.8vw, 1.7rem);
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            white-space: nowrap;
        }
        .os-kpi-tag {
            font-size: clamp(0.72rem, 0.85vw, 0.82rem);
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .os-tag-green { color: var(--emerald-soft); }
        .os-tag-muted { color: var(--text-secondary); }
        .os-tag-blue  { color: var(--sky); }

        /* Main 2-column split spacing & stacking breakpoint */
        .st-key-main_split > div[data-testid="stHorizontalBlock"] {
            column-gap: clamp(1.35rem, 2.1vw, 2rem) !important;
            row-gap: 1.35rem !important;
        }
        @media (max-width: 1040px) {
            .st-key-main_split > div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            .st-key-main_split > div[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }

        /* Viewport frame rounding & proportional 16:9 stage */
        .st-key-viewport_box {
            margin-bottom: 0.85rem !important;
            background-color: #080A0A !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            overflow: hidden !important;
        }
        .st-key-viewport_box [data-testid="stVideo"],
        .st-key-viewport_box video {
            width: 100% !important;
            aspect-ratio: 16 / 9 !important;
            max-height: 62vh !important;
            object-fit: contain !important;
            display: block !important;
            background-color: #080A0A !important;
            border-radius: 11px !important;
        }

        /* Overlay bar below native video player */
        .st-key-overlay_bar {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 0.75rem 1.15rem !important;
            box-sizing: border-box !important;
        }
        .os-overlay-status {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            min-height: 2.25rem;
            font-size: 0.84rem;
            color: var(--text-secondary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            font-variant-numeric: tabular-nums;
        }
        .os-overlay-status-active {
            color: var(--emerald-soft);
            font-weight: 500;
        }

        /* Right panel header & cards */
        .st-key-objects_panel {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 1.25rem 1.35rem !important;
            gap: 1.1rem !important;
            container-type: inline-size !important;
            box-sizing: border-box !important;
        }
        @container (max-width: 330px) {
            .st-key-objects_panel > [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                row-gap: 0.65rem !important;
            }
            .st-key-objects_panel > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        .st-key-os_obj_scroll {
            gap: 1rem !important;
            padding-right: 0.35rem !important;
        }
        @container (max-width: 340px) {
            .st-key-os_obj_scroll > [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                row-gap: 0.9rem !important;
            }
            .st-key-os_obj_scroll > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        [class*="st-key-obj_card_"] {
            background-color: #181C1C !important;
            border: 1px solid #262D2D !important;
            border-radius: 11px !important;
            padding: 0.85rem !important;
            gap: 0.65rem !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
        }
        /* Keep Streamlit-generated inner wrappers inside padded containers */
        .st-key-objects_panel > *,
        .st-key-objects_panel [data-testid="stHorizontalBlock"],
        .st-key-os_obj_scroll > *,
        .st-key-os_obj_scroll [data-testid="stHorizontalBlock"],
        [class*="st-key-obj_card_"] > *,
        [class*="st-key-obj_card_"] [data-testid="stElementContainer"],
        [class*="st-key-obj_card_"] .stButton,
        [class*="st-key-obj_card_"] .stMarkdown,
        [class*="st-key-thumb_btn_"],
        [class*="st-key-iso_btn_"],
        .st-key-overlay_bar > *,
        .st-key-upload_card > * {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
        }

        .os-panel-hdr {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            height: 2.3rem;
        }
        .os-panel-title {
            font-size: clamp(0.98rem, 1.15vw, 1.1rem);
            font-weight: 700;
            color: var(--text-primary);
            white-space: nowrap;
        }
        .os-count-pill {
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--text-secondary);
            background: #232828;
            border: 1px solid var(--border-strong);
            border-radius: 6px;
            padding: 0.1rem 0.5rem;
            font-variant-numeric: tabular-nums;
        }
        .os-card-hdr {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.1rem;
        }
        .os-card-name {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.94rem;
            font-weight: 600;
            color: var(--text-primary);
            min-width: 0;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .os-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .os-card-meta {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
            flex-shrink: 0;
        }
        .os-hits { color: var(--text-secondary); }
        .os-conf { color: var(--emerald-soft); font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _inject_thumb_button_css(
    cards: List[Dict[str, Any]],
    video_path: str,
    isolated_vec_id: Optional[int],
    grid_mode: bool,
) -> None:
    _ = grid_mode
    if not cards:
        return
    rules: List[str] = []
    for card in cards:
        vid = card["vec_id"]
        p_thumb = card["p_thumb"]
        mtime = Path(p_thumb).stat().st_mtime if (p_thumb and Path(p_thumb).exists()) else 0.0
        uri = _build_thumbnail_data_uri(
            p_thumb=p_thumb,
            video_path=video_path,
            timestamp_sec=float(card["peak_ts"]),
            badge_text=_format_mm_ss(float(card["peak_ts"])),
            thumb_mtime=mtime,
        )
        is_sel = isolated_vec_id == vid
        border_css = f"2px solid {card['color']}" if is_sel else "1px solid #2A3030"
        shadow_css = f"0 0 0 2px {card['color']}44" if is_sel else "none"
        rules.append(
            f"""
            .st-key-thumb_btn_{vid} button {{
                background-image: url("{uri}") !important;
                background-size: cover !important;
                background-position: center !important;
                background-repeat: no-repeat !important;
                aspect-ratio: 16 / 9 !important;
                width: 100% !important;
                height: auto !important;
                min-height: 0 !important;
                padding: 0 !important;
                border: {border_css} !important;
                border-radius: 8px !important;
                box-shadow: {shadow_css} !important;
                background-color: #0D0F0F !important;
                transition: border-color 0.14s ease, transform 0.14s ease !important;
            }}
            .st-key-thumb_btn_{vid} button:hover {{
                border-color: {card['color']} !important;
                transform: translateY(-1px);
            }}
            """
        )
    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — Runtime Profile & Pipeline Parameters Only
# ---------------------------------------------------------------------------
def _render_sidebar() -> Tuple[PipelineConfig, TextEncoder]:
    saved_ui = _load_ui_settings()
    default_profile = str(saved_ui.get("profile", "normal"))
    default_profile_idx = KEY_TO_PROFILE_IDX.get(default_profile, 0)
    default_yolo_model = str(saved_ui.get("yolo_model", "yolo26s.pt"))
    default_yolo_conf = float(saved_ui.get("yolo_conf", 0.35))
    default_colab_url = str(saved_ui.get("colab_url") or os.environ.get("DETIC_API_URL", ""))

    with st.sidebar:
        st.header("Runtime Profile")

        profile_label = st.radio(
            "Execution Mode",
            options=PROFILE_OPTIONS,
            index=default_profile_idx,
        )
        profile_key = PROFILE_TO_KEY[profile_label]

        available_models = _discover_local_models(Path("models"), profile_key)
        if default_yolo_model in available_models:
            default_yolo_idx = available_models.index(default_yolo_model)
        else:
            saved_stem = Path(default_yolo_model).stem.lower()
            default_yolo_idx = next(
                (i for i, name in enumerate(available_models) if Path(name).stem.lower() == saved_stem),
                0,
            )

        selected_model = st.selectbox(
            "YOLO26 Model",
            options=available_models,
            index=default_yolo_idx,
        )
        selected_conf = float(
            st.slider(
                "Detection Confidence",
                min_value=0.15,
                max_value=0.80,
                value=default_yolo_conf,
                step=0.05,
            )
        )

        colab_url = default_colab_url
        if profile_key == "normal":
            colab_url = st.text_input(
                "Colab T4 API URL (optional)",
                value=default_colab_url,
                placeholder="https://xxxx.trycloudflare.com/?token=...",
            )
            cfg = PipelineConfig.from_profile(
                "normal",
                colab_url=colab_url,
                yolo_model=selected_model,
                yolo_conf=selected_conf,
            )
            if colab_url.strip():
                if st.session_state.get("auto_checked_url") != colab_url.strip():
                    st.session_state["auto_checked_url"] = colab_url.strip()
                    try:
                        with build_detector(cfg) as det:
                            st.session_state["health_status"] = det.health_check()
                    except Exception as exc:
                        st.session_state["health_status"] = (False, str(exc))
                if st.button("Check Colab /health", use_container_width=True):
                    try:
                        with build_detector(cfg) as det:
                            st.session_state["health_status"] = det.health_check()
                    except Exception as exc:
                        st.session_state["health_status"] = (False, str(exc))
                if st.session_state.get("health_status") is not None:
                    ok_h, msg_h = st.session_state["health_status"]
                    if ok_h:
                        st.success(msg_h)
                    else:
                        st.warning(msg_h)
            else:
                st.caption("Active detector: local `YOLO26` PyTorch (`auto` GPU/CPU)")
        else:
            cfg = PipelineConfig.from_profile(
                "cpu",
                yolo_model=selected_model,
                yolo_conf=selected_conf,
            )
            st.caption("Active detector: local `YOLO26` ONNX Runtime (`cpu`, cached)")

        cfg.ensure_dirs()

        new_settings = {
            "profile": profile_key,
            "yolo_model": selected_model,
            "yolo_conf": selected_conf,
            "colab_url": colab_url,
        }
        if new_settings != {
            "profile": saved_ui.get("profile"),
            "yolo_model": saved_ui.get("yolo_model"),
            "yolo_conf": saved_ui.get("yolo_conf"),
            "colab_url": saved_ui.get("colab_url"),
        }:
            _save_ui_settings(new_settings)

        text_enc = load_cached_text_encoder(cfg.colab_url, cfg.embed_dim)
        if text_enc.backend == "open_clip":
            st.caption("CLIP Encoder: `open_clip` (local)")
        elif text_enc.backend == "colab_api":
            st.caption("CLIP Encoder: `colab_api` (remote)")
        else:
            st.warning("CLIP Encoder: `hash_fallback`")

        st.divider()

        with st.expander("Pipeline Parameters", expanded=False):
            cfg.use_mad = st.checkbox("Use Adaptive Frame Skipping", value=cfg.use_mad)
            cfg.auto_calibrate_mad = st.checkbox(
                "Self-adaptive online threshold (no tau needed)",
                value=cfg.auto_calibrate_mad,
            )
            cfg.adaptive_min_gap_sec = float(
                st.slider(
                    "Min keyframe spacing (s)",
                    min_value=0.20,
                    max_value=0.35,
                    value=float(cfg.adaptive_min_gap_sec),
                    step=0.05,
                    disabled=not cfg.auto_calibrate_mad,
                )
            )
            cfg.mad_metric = st.selectbox(
                "MAD Metric (manual override)",
                options=["global_mad", "block_max_mad"],
                index=0,
                disabled=cfg.auto_calibrate_mad,
            )
            cfg.tau_motion = float(
                st.number_input(
                    "tau_motion (manual override)",
                    min_value=0.0,
                    max_value=255.0,
                    value=float(cfg.tau_motion),
                    step=0.5,
                    disabled=cfg.auto_calibrate_mad,
                )
            )
            cfg.tau_gap = float(
                st.number_input("tau_gap (s)", min_value=0.0, max_value=30.0, value=float(cfg.tau_gap), step=0.25)
            )
            cfg.tau_min = float(
                st.number_input("tau_min (s)", min_value=0.0, max_value=30.0, value=float(cfg.tau_min), step=0.25)
            )
            cfg.use_spatial_gating = st.checkbox("IoU + Cosine Track Gating", value=cfg.use_spatial_gating)
            cfg.score_weighted_pooling = st.checkbox("Score-Weighted Pooling", value=cfg.score_weighted_pooling)
            cfg.use_clip_crop_embeddings = st.checkbox("CLIP Crop Embeddings", value=cfg.use_clip_crop_embeddings)
            cfg.yolo_adaptive_imgsz = st.checkbox(
                "Adaptive native resolution (rect ONNX)",
                value=cfg.yolo_adaptive_imgsz,
            )
            cfg.yolo_conf_low = float(
                st.slider(
                    "Hysteresis low confidence",
                    min_value=0.05,
                    max_value=0.40,
                    value=float(cfg.yolo_conf_low),
                    step=0.05,
                )
            )
            cfg.yolo_iou = float(
                st.slider(
                    "YOLO NMS IoU",
                    min_value=0.30,
                    max_value=0.85,
                    value=float(cfg.yolo_iou),
                    step=0.05,
                )
            )
            cfg.index_mode = st.selectbox(
                "Faiss Index Mode",
                options=["auto", "ivfpq", "opq_ivfpq", "ivf_sq8", "ivf_flat", "flat"],
                index=0,
            )
            cfg.alpha = float(
                st.slider("Stage 2 alpha", min_value=0.0, max_value=1.0, value=float(cfg.alpha), step=0.05)
            )
            cfg.tau_sim = float(
                st.slider("Stage 2 tau_sim", min_value=0.0, max_value=1.0, value=float(cfg.tau_sim), step=0.05)
            )
            st.checkbox("Force Re-index on Analyze", value=False, key="os_force_reindex")

    return cfg, text_enc


# ---------------------------------------------------------------------------
# Timestamp Helpers
# ---------------------------------------------------------------------------
def _queue_timestamp(ts: float, duration_sec: float) -> None:
    clamped = max(0.0, min(float(duration_sec), float(ts)))
    st.session_state["pending_timestamp"] = clamped
    st.session_state["video_seek_nonce"] = int(st.session_state.get("video_seek_nonce", 0)) + 1


# ---------------------------------------------------------------------------
# Cached Annotated Video Rendering (Smooth H.264 Playback)
# ---------------------------------------------------------------------------
def _get_or_render_annotated_video(
    video_path: str,
    video_slug: str,
    index_mtime: float,
    active_categories: Set[str],
    dets_by_frame: Dict[int, List[Dict[str, Any]]],
    fps: float,
    show_boxes: bool,
    show_labels: bool,
    interpolate_boxes: bool = True,
) -> str:
    """Return path to a cached H.264 MP4 with active bounding boxes/labels baked in."""
    key_payload = json.dumps(
        {
            "slug": video_slug,
            "mtime": round(float(index_mtime), 2),
            "cats": sorted(str(c).strip().lower() for c in active_categories),
            "boxes": bool(show_boxes),
            "labels": bool(show_labels),
            "interp": bool(interpolate_boxes),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:12]
    out_path = PREVIEWS_DIR / f"{video_slug}_{digest}.mp4"
    if out_path.exists() and out_path.stat().st_size > 0:
        return str(out_path)
    return render_annotated_video(
        video_path=video_path,
        output_path=str(out_path),
        active_categories=active_categories,
        detections_by_frame=dets_by_frame,
        fps=fps,
        show_boxes=show_boxes,
        show_labels=show_labels,
        box_style="clean",
        interpolate_boxes=interpolate_boxes,
    )


# ---------------------------------------------------------------------------
# Screen 1 — Upload Screen
# ---------------------------------------------------------------------------
def _render_upload_screen(cfg: PipelineConfig, text_enc: TextEncoder) -> None:
    st.markdown(
        """
        <div class="os-navbar-upload">
            <div class="os-brand">Object Sense</div>
            <div class="os-nav-sub">Upload a video to find the objects within</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=False, key="upload_card"):
        uploaded = st.file_uploader(
            "Upload video",
            type=UPLOAD_TYPES,
            accept_multiple_files=False,
            label_visibility="collapsed",
            key="os_video_uploader",
        )

        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("uploaded_file_sig") != file_sig:
                video_path, video_slug, orig_name = _persist_uploaded_video(uploaded)
                dur_sec, fps = _get_video_duration_fps(video_path)
                st.session_state["uploaded_file_sig"] = file_sig
                st.session_state["active_video_path"] = video_path
                st.session_state["active_video_slug"] = video_slug
                st.session_state["active_video_name"] = orig_name
                st.session_state["active_video_duration"] = dur_sec
                st.session_state["active_video_fps"] = fps
        else:
            for k in (
                "uploaded_file_sig",
                "active_video_path",
                "active_video_slug",
                "active_video_name",
                "active_video_duration",
                "active_video_fps",
            ):
                st.session_state.pop(k, None)

        video_path = st.session_state.get("active_video_path")
        video_slug = st.session_state.get("active_video_slug")
        video_name = st.session_state.get("active_video_name")
        video_dur = float(st.session_state.get("active_video_duration", 0.0))

        is_ready = bool(uploaded is not None and video_path and video_slug and Path(video_path).exists())

        if is_ready:
            st.markdown(
                f"""
                <div class="os-selected-bar">
                    <div class="os-selected-left">
                        <span class="os-selected-tag">&#x1F3AC; Selected Video</span>
                        <span class="os-selected-name">{html.escape(str(video_name))}</span>
                    </div>
                    <span class="os-selected-dur">{_format_mm_ss(video_dur)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        foot_l, foot_r = st.columns([1.65, 1.15], gap="medium", vertical_alignment="center")
        if is_ready:
            foot_l.markdown(
                '<div class="os-ready-text"><span class="os-ready-dot"></span>Ready for detection</div>',
                unsafe_allow_html=True,
            )
        else:
            foot_l.markdown(
                '<div class="os-ready-empty"></div>',
                unsafe_allow_html=True,
            )

        analyze_clicked = foot_r.button(
            "Analyze Video  →",
            type="primary",
            use_container_width=True,
            disabled=not is_ready,
            key="os_analyze_btn",
        )

        if analyze_clicked and is_ready:
            progress_slot = st.empty()
            try:
                force_reindex = bool(st.session_state.get("os_force_reindex", False))
                has_cached_index = _index_exists(Path(cfg.index_dir) / str(video_slug))
                if force_reindex or not has_cached_index:
                    bar = progress_slot.progress(0.0, text="Preparing video pipeline...")
                    _run_offline_indexing(
                        video_path=str(video_path),
                        video_slug=str(video_slug),
                        cfg=cfg,
                        text_enc=text_enc,
                        progress_bar=bar,
                    )
                # Reset result-screen state cleanly for the new run
                st.session_state["current_timestamp"] = 0.0
                st.session_state["pending_timestamp"] = 0.0
                st.session_state["video_seek_nonce"] = 0
                st.session_state["isolated_vec_id"] = None
                st.session_state["obj_search_input"] = ""
                st.session_state["last_search_cache_key"] = None
                st.session_state["last_search_vec_ids"] = None
                st.session_state["last_query_ms"] = None
                st.session_state["filter_initialized_slug"] = None
                st.session_state["screen"] = "results"
                st.rerun()
            except Exception as exc:
                progress_slot.empty()
                st.error(f"Analysis failed: {exc}")


# ---------------------------------------------------------------------------
# Screen 2 — Result Screen
# ---------------------------------------------------------------------------
def _render_results_screen(cfg: PipelineConfig) -> None:
    video_path = str(st.session_state.get("active_video_path") or "")
    video_slug = str(st.session_state.get("active_video_slug") or "")
    video_name = str(st.session_state.get("active_video_name") or Path(video_path).name)
    index_dir = Path(cfg.index_dir) / video_slug

    if not video_path or not Path(video_path).exists() or not _index_exists(index_dir):
        st.session_state["screen"] = "upload"
        st.rerun()
        return

    retriever = load_cached_retriever(
        index_dir=str(index_dir),
        mtime_token=_index_mtime_token(index_dir),
        colab_url=cfg.colab_url,
        nprobe=cfg.nprobe,
        embed_dim=cfg.embed_dim,
    )
    ingest_stats = retriever.ingest_stats or {}
    dets_by_frame = retriever.detections_by_frame or {}

    duration_sec, fps = _get_video_duration_fps(video_path)
    if ingest_stats.get("duration_sec"):
        duration_sec = max(0.1, float(ingest_stats["duration_sec"]))
    if ingest_stats.get("fps"):
        fps = max(1e-3, float(ingest_stats["fps"]))

    # Pre-widget pending timestamp synchronization
    if "pending_timestamp" in st.session_state:
        pending_t = max(0.0, min(duration_sec, float(st.session_state.pop("pending_timestamp"))))
        st.session_state["current_timestamp"] = pending_t
    else:
        cur_t = max(0.0, min(duration_sec, float(st.session_state.get("current_timestamp", 0.0))))
        st.session_state["current_timestamp"] = cur_t

    st.session_state.setdefault("video_seek_nonce", 0)
    st.session_state.setdefault("obj_search_input", "")
    st.session_state.setdefault("show_boxes", True)
    st.session_state.setdefault("show_labels", True)
    st.session_state.setdefault("grid_view", False)
    st.session_state.setdefault("isolated_vec_id", None)

    all_cards = _build_interval_cards(
        metadata=retriever.metadata,
        detections_by_frame=dets_by_frame,
        fps=fps,
        duration_sec=duration_sec,
    )

    # Per-class counts & filter checkbox initialization
    class_counts: Dict[str, int] = {}
    for c in all_cards:
        class_counts[c["class_label"]] = class_counts.get(c["class_label"], 0) + 1
    all_classes = sorted(class_counts.keys())

    if st.session_state.get("filter_initialized_slug") != video_slug:
        for cls in all_classes:
            st.session_state[f"flt_{video_slug}_{cls}"] = True
        st.session_state["filter_initialized_slug"] = video_slug
    else:
        for cls in all_classes:
            st.session_state.setdefault(f"flt_{video_slug}_{cls}", True)

    # Handle pending filter reset before widgets render
    if st.session_state.pop("pending_reset_filters", False):
        st.session_state["obj_search_input"] = ""
        st.session_state["isolated_vec_id"] = None
        st.session_state["last_search_cache_key"] = None
        st.session_state["last_search_vec_ids"] = None
        st.session_state["last_query_ms"] = None
        for cls in all_classes:
            st.session_state[f"flt_{video_slug}_{cls}"] = True

    # Evaluate Search BEFORE rendering KPI cards so QUERY LATENCY stays exact
    query_text = str(st.session_state.get("obj_search_input", "")).strip()
    if query_text and all_cards:
        cache_key = f"{index_dir}:{query_text.lower()}:{cfg.tau_sim}:{cfg.alpha}"
        if st.session_state.get("last_search_cache_key") != cache_key:
            resp = retriever.retrieve(
                query_text,
                top_k=max(cfg.display_top_k, len(retriever.metadata)),
                shortlist_k_prime=max(cfg.shortlist_k_prime, cfg.display_top_k),
                tau_sim=cfg.tau_sim,
                alpha=cfg.alpha,
            )
            st.session_state["last_search_cache_key"] = cache_key
            st.session_state["last_search_vec_ids"] = [int(r.vec_id) for r in resp.results]
            st.session_state["last_query_ms"] = float(resp.t_search_ms)
            st.session_state["last_encode_ms"] = float(resp.t_encode_ms)
        matched_ids: List[int] = list(st.session_state.get("last_search_vec_ids") or [])
        card_by_id = {c["vec_id"]: c for c in all_cards}
        searched_cards = [card_by_id[vid] for vid in matched_ids if vid in card_by_id]
    else:
        st.session_state["last_search_cache_key"] = None
        st.session_state["last_search_vec_ids"] = None
        st.session_state["last_query_ms"] = None
        st.session_state["last_encode_ms"] = None
        searched_cards = list(all_cards)

    visible_classes = {
        cls for cls in all_classes if st.session_state.get(f"flt_{video_slug}_{cls}", True)
    }
    filtered_cards = [c for c in searched_cards if c["class_label"] in visible_classes]

    # Clear isolation if isolated card is filtered out
    iso_vid = st.session_state.get("isolated_vec_id")
    iso_card = next((c for c in filtered_cards if c["vec_id"] == iso_vid), None)
    if iso_vid is not None and iso_card is None:
        st.session_state["isolated_vec_id"] = None
        iso_vid = None

    # ---------------- Top Navbar ----------------
    with st.container(border=False, key="result_nav"):
        nav_l, nav_mid, nav_r = st.columns([0.78, 3.35, 1.15], gap="medium", vertical_alignment="center")
        if nav_l.button("← New Video", use_container_width=True, key="os_back_btn"):
            for k in (
                "uploaded_file_sig",
                "active_video_path",
                "active_video_slug",
                "active_video_name",
                "active_video_duration",
                "active_video_fps",
            ):
                st.session_state.pop(k, None)
            st.session_state["isolated_vec_id"] = None
            st.session_state["obj_search_input"] = ""
            st.session_state["last_search_cache_key"] = None
            st.session_state["last_search_vec_ids"] = None
            st.session_state["last_query_ms"] = None
            st.session_state["screen"] = "upload"
            st.rerun()
        nav_mid.markdown(
            f'<div class="os-result-filename">{html.escape(video_name)}</div>',
            unsafe_allow_html=True,
        )
        nav_r.markdown('<div class="os-result-brand">Object Sense</div>', unsafe_allow_html=True)

    # ---------------- 4 Full-Width KPI Cards ----------------
    r_drop = ingest_stats.get("r_drop_pct")
    r_drop_str = f"{float(r_drop):.1f}%" if r_drop is not None else "—"
    regime_str = str(ingest_stats.get("detected_regime") or "")

    fps_eff = ingest_stats.get("fps_effective")
    fps_str = f"{float(fps_eff):.1f} fps" if fps_eff is not None else "—"
    skim_val = ingest_stats.get("skimming_ratio")
    skim_str = f"{float(skim_val):.2f}x" if skim_val is not None else ""

    q_ms = st.session_state.get("last_query_ms")
    q_ms_str = f"{float(q_ms):.2f} ms" if q_ms is not None else "—"

    idx_count = len(all_cards)
    idx_type_str = _format_index_type(ingest_stats.get("index_type"))

    st.markdown(
        f"""
        <div class="os-kpi-grid">
            <div class="os-kpi-card">
                <div class="os-kpi-label">Frame Reduction</div>
                <div class="os-kpi-bottom">
                    <span class="os-kpi-val">{html.escape(r_drop_str)}</span>
                    <span class="os-kpi-tag os-tag-green">{html.escape(regime_str)}</span>
                </div>
            </div>
            <div class="os-kpi-card">
                <div class="os-kpi-label">Effective FPS / Skim</div>
                <div class="os-kpi-bottom">
                    <span class="os-kpi-val">{html.escape(fps_str)}</span>
                    <span class="os-kpi-tag os-tag-green">{html.escape(skim_str)}</span>
                </div>
            </div>
            <div class="os-kpi-card">
                <div class="os-kpi-label">Query Latency</div>
                <div class="os-kpi-bottom">
                    <span class="os-kpi-val">{html.escape(q_ms_str)}</span>
                    <span class="os-kpi-tag os-tag-muted">Stage 1+2</span>
                </div>
            </div>
            <div class="os-kpi-card">
                <div class="os-kpi-label">Indexed Intervals</div>
                <div class="os-kpi-bottom">
                    <span class="os-kpi-val">{idx_count}</span>
                    <span class="os-kpi-tag os-tag-blue">{html.escape(idx_type_str)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Main 2-Column Layout ----------------
    index_mtime = _index_mtime_token(index_dir)
    with st.container(key="main_split"):
        left_col, right_col = st.columns([1.65, 1.0], gap="large", vertical_alignment="top")

        with left_col:
            if iso_card is not None:
                active_categories: Set[str] = {iso_card["class_label"]}
            else:
                active_categories = {c["class_label"] for c in filtered_cards}

            cur_ts_disp = float(st.session_state.get("current_timestamp", 0.0))
            show_boxes = bool(st.session_state.get("show_boxes", True))
            show_labels = bool(show_boxes and st.session_state.get("show_labels", True))
            seek_nonce = int(st.session_state.get("video_seek_nonce", 0))

            with st.container(key="viewport_box"):
                playable_mp4 = video_path
                try:
                    with st.spinner("Preparing video preview..."):
                        playable_mp4 = _get_or_render_annotated_video(
                            video_path=video_path,
                            video_slug=video_slug,
                            index_mtime=index_mtime,
                            active_categories=active_categories,
                            dets_by_frame=dets_by_frame,
                            fps=fps,
                            show_boxes=show_boxes,
                            show_labels=show_labels,
                            interpolate_boxes=cfg.interpolate_boxes,
                        )
                except Exception as exc:
                    if show_boxes:
                        st.error(f"Could not render annotated video: {exc}")
                    playable_mp4 = video_path

                with st.container(key=f"native_video_{seek_nonce}"):
                    st.video(
                        playable_mp4,
                        format="video/mp4",
                        start_time=int(round(cur_ts_disp)),
                    )

            # Clean Overlay Bar (no sliders, keep Boxes & Labels checkboxes)
            with st.container(border=False, key="overlay_bar"):
                c_box, c_lbl, c_status = st.columns(
                    [0.9, 0.95, 2.6],
                    gap="medium",
                    vertical_alignment="center",
                )
                boxes_on = c_box.checkbox("Boxes", key="show_boxes")
                c_lbl.checkbox("Labels", key="show_labels", disabled=not boxes_on)

                if iso_card is not None:
                    status_text = f"Isolating: {iso_card['display']} ({_format_mm_ss(iso_card['peak_ts'])})"
                    status_cls = "os-overlay-status os-overlay-status-active"
                elif not boxes_on:
                    status_text = "Detection overlays hidden"
                    status_cls = "os-overlay-status"
                else:
                    n_cls = len(active_categories)
                    status_text = f"Showing {n_cls} object class{'es' if n_cls != 1 else ''}"
                    status_cls = "os-overlay-status"

                c_status.markdown(
                    f'<div class="{status_cls}">{html.escape(status_text)}</div>',
                    unsafe_allow_html=True,
                )

        with right_col:
            with st.container(border=False, key="objects_panel"):
                hdr_l, hdr_r = st.columns([2.1, 1.0], gap="small", vertical_alignment="center")
                hdr_l.markdown(
                    f"""
                    <div class="os-panel-hdr">
                        <span class="os-panel-title">Detected Objects</span>
                        <span class="os-count-pill">{len(filtered_cards)}/{len(all_cards)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                grid_mode = hdr_r.toggle("⊞ Grid", key="grid_view")

                s_col, f_col = st.columns([1.75, 1.15], gap="small", vertical_alignment="center")
                s_col.text_input(
                    "Search objects",
                    placeholder="🔍  Search objects...",
                    label_visibility="collapsed",
                    key="obj_search_input",
                )

                if len(all_classes) == 0 or len(visible_classes) == len(all_classes):
                    filter_label = "Filter: All"
                else:
                    filter_label = f"Filter: {len(visible_classes)}/{len(all_classes)}"

                with f_col.popover(filter_label, use_container_width=True):
                    if st.button("Select All", use_container_width=True, key="os_flt_all"):
                        for cls in all_classes:
                            st.session_state[f"flt_{video_slug}_{cls}"] = True
                        st.rerun()
                    if st.button("Clear", use_container_width=True, key="os_flt_clr"):
                        for cls in all_classes:
                            st.session_state[f"flt_{video_slug}_{cls}"] = False
                        st.rerun()
                    if all_classes:
                        st.divider()
                        for cls in all_classes:
                            st.checkbox(
                                f"{cls.title()} ({class_counts[cls]})",
                                key=f"flt_{video_slug}_{cls}",
                            )
                    else:
                        st.caption("No detected classes.")

                _inject_thumb_button_css(
                    cards=filtered_cards,
                    video_path=video_path,
                    isolated_vec_id=iso_vid,
                    grid_mode=grid_mode,
                )

                scroll_container = st.container(height=420, border=False, key="os_obj_scroll")
                with scroll_container:
                    if not all_cards:
                        st.info("No objects were detected in this video.")
                    elif not filtered_cards:
                        st.info("No detected objects match your current search or filter.")
                        if st.button("Reset filters", use_container_width=True, key="os_reset_flt"):
                            st.session_state["pending_reset_filters"] = True
                            st.rerun()
                    elif grid_mode:
                        cols = st.columns(2, gap="medium")
                        for idx, card in enumerate(filtered_cards):
                            vid = card["vec_id"]
                            is_sel = iso_vid == vid
                            with cols[idx % 2]:
                                with st.container(border=False, key=f"obj_card_{vid}"):
                                    st.markdown(
                                        f"""
                                        <div class="os-card-hdr">
                                            <span class="os-card-name">
                                                <span class="os-dot" style="background:{card['color']};"></span>
                                                {html.escape(card['display'])}
                                            </span>
                                            <span class="os-card-meta">
                                                <span class="os-conf">{card['confidence']:.0%}</span>
                                            </span>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                                    if st.button(
                                        " ",
                                        key=f"thumb_btn_{vid}",
                                        use_container_width=True,
                                        help=f"Jump to {_format_mm_ss(card['peak_ts'])}",
                                    ):
                                        _queue_timestamp(card["peak_ts"], duration_sec)
                                        st.rerun()
                                    if st.button(
                                        "Isolated ✓" if is_sel else "Isolate",
                                        type="primary" if is_sel else "secondary",
                                        key=f"iso_btn_{vid}",
                                        use_container_width=True,
                                    ):
                                        if is_sel:
                                            st.session_state["isolated_vec_id"] = None
                                        else:
                                            st.session_state["isolated_vec_id"] = vid
                                            _queue_timestamp(card["peak_ts"], duration_sec)
                                        st.rerun()
                    else:
                        for card in filtered_cards:
                            vid = card["vec_id"]
                            is_sel = iso_vid == vid
                            with st.container(border=False, key=f"obj_card_{vid}"):
                                st.markdown(
                                    f"""
                                    <div class="os-card-hdr">
                                        <span class="os-card-name">
                                            <span class="os-dot" style="background:{card['color']};"></span>
                                            {html.escape(card['display'])}
                                        </span>
                                        <span class="os-card-meta">
                                            <span class="os-hits">{card['hit_count']}x</span>
                                            <span class="os-conf">{card['confidence']:.0%}</span>
                                        </span>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                if st.button(
                                    " ",
                                    key=f"thumb_btn_{vid}",
                                    use_container_width=True,
                                    help=f"Jump to {_format_mm_ss(card['peak_ts'])}",
                                ):
                                    _queue_timestamp(card["peak_ts"], duration_sec)
                                    st.rerun()
                                if st.button(
                                    "Isolated ✓" if is_sel else "Isolate",
                                    type="primary" if is_sel else "secondary",
                                    key=f"iso_btn_{vid}",
                                    use_container_width=True,
                                ):
                                    if is_sel:
                                        st.session_state["isolated_vec_id"] = None
                                    else:
                                        st.session_state["isolated_vec_id"] = vid
                                        _queue_timestamp(card["peak_ts"], duration_sec)
                                    st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.session_state.setdefault("screen", "upload")
    st.session_state.setdefault("health_status", None)
    st.session_state.setdefault("auto_checked_url", None)

    _inject_global_css()
    cfg, text_enc = _render_sidebar()

    if st.session_state.get("screen") == "results":
        _render_results_screen(cfg)
    else:
        _render_upload_screen(cfg, text_enc)


if __name__ == "__main__":
    main()
