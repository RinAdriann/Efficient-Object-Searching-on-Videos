from dataclasses import replace
import html
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import pandas as pd
import streamlit as st

from config import PipelineConfig
from evaluation.dataset_prep import make_clip_meta, scan_corpus_dir
from evaluation.registry import REGIME_QUERIES
from evaluation.run_benchmark import run_baselines, run_corpus_ablation
from pipeline.detector import build_detector, detect_keyframe_stream
from pipeline.indexer import build_and_save_index
from pipeline.ingest import stream_keyframe_batches
from pipeline.retriever import RetrievalResponse, RetrievalResult, TextEncoder, TwoStageRetriever
from pipeline.temporal import build_temporal_intervals
from pipeline.visualizer import get_annotated_frame, get_category_color_hex

st.set_page_config(layout="wide", page_title="Efficient Video Object Search")

UI_SETTINGS_PATH = Path("storage/ui_settings.json")
YOLO_MODELS = ["yolo26s.pt", "yolo26n.pt", "yolo26m.pt", "yoloe-26s-seg.pt"]
PROFILE_OPTIONS = ["Normal (GPU / Colab T4 API)", "Full CPU (ONNX Optimized)"]
PROFILE_TO_KEY = {
    "Normal (GPU / Colab T4 API)": "normal",
    "Full CPU (ONNX Optimized)": "cpu",
}
KEY_TO_PROFILE_IDX = {"normal": 0, "cpu": 1}


def _load_ui_settings() -> Dict[str, Any]:
    if UI_SETTINGS_PATH.exists():
        try:
            data = json.loads(UI_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_ui_settings(data: Dict[str, Any]) -> None:
    try:
        UI_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def _format_mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _video_slug(video_path: str, datasets_dir: str) -> str:
    vp = Path(video_path)
    ds = Path(datasets_dir)
    try:
        rel = vp.resolve().relative_to(ds.resolve()).with_suffix("")
        raw = "__".join(rel.parts)
    except Exception:
        raw = vp.stem
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_") or "video"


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
        return dur, fps
    finally:
        cap.release()


def _discover_dataset_videos(datasets_dir: str) -> List[Dict[str, str]]:
    root = Path(datasets_dir)
    if not root.exists():
        return []
    duration_rank = {"30s": 0, "1m": 1, "5m": 2, "10m": 3}
    entries: List[Dict[str, str]] = []
    for mp4 in sorted(root.rglob("*.mp4")):
        if "raw" in mp4.parts or "_norm" in mp4.parts:
            continue
        try:
            rel = mp4.relative_to(root)
            label = " / ".join(rel.parts)
            dur_part = rel.parts[1] if len(rel.parts) >= 2 else ""
            reg_part = rel.parts[0] if len(rel.parts) >= 1 else ""
        except ValueError:
            label = mp4.name
            dur_part = ""
            reg_part = ""
        entries.append(
            {
                "label": label,
                "path": str(mp4),
                "regime": reg_part,
                "slug": _video_slug(str(mp4), datasets_dir),
                "_sort": (reg_part, duration_rank.get(dur_part, 99), mp4.name),
            }
        )
    entries.sort(key=lambda e: e.pop("_sort"))
    return entries


def _resolve_index_dir(cfg: PipelineConfig, video_slug: str) -> Path:
    per_video = Path(cfg.index_dir) / video_slug
    if (per_video / "faiss.index").exists():
        return per_video
    flat_root = Path(cfg.index_dir)
    if (flat_root / "faiss.index").exists():
        return flat_root
    return per_video


def _index_mtime_token(index_dir: Path) -> float:
    faiss_file = index_dir / "faiss.index"
    return faiss_file.stat().st_mtime if faiss_file.exists() else 0.0


@st.cache_resource
def load_cached_text_encoder(colab_url: str, embed_dim: int) -> TextEncoder:
    """Cache the CLIP text/image encoder across reruns."""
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
    """Cache Faiss index, read-only np.memmap, metadata, and text encoder."""
    _ = mtime_token
    cfg = PipelineConfig(
        index_dir=index_dir,
        colab_url=colab_url,
        nprobe=nprobe,
        embed_dim=embed_dim,
    )
    encoder = load_cached_text_encoder(colab_url, embed_dim)
    return TwoStageRetriever(cfg, index_dir=index_dir, text_encoder=encoder.encode)


def _summarize_categories(
    metadata: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    first_seen: Dict[str, float] = {}
    for meta in metadata.values():
        lbl = str(meta.get("class_label", "")).strip().lower()
        if not lbl:
            continue
        counts[lbl] = counts.get(lbl, 0) + 1
        t_start = float(meta.get("t_start", 0.0))
        if lbl not in first_seen or t_start < first_seen[lbl]:
            first_seen[lbl] = t_start
    return [
        {
            "label": lbl,
            "count": counts[lbl],
            "first_seen": first_seen[lbl],
            "color": get_category_color_hex(lbl),
        }
        for lbl in counts
    ]


def _render_timeline_svg(
    duration_sec: float,
    current_ts: float,
    intervals: List[Dict[str, Any]],
) -> str:
    dur = max(0.1, float(duration_sec))
    playhead_pct = max(0.0, min(100.0, (current_ts / dur) * 100.0))
    rects: List[str] = []
    for iv in intervals:
        t0 = max(0.0, float(iv["t_start"]))
        t1 = min(dur, max(t0 + 0.15, float(iv["t_end"])))
        x_pct = (t0 / dur) * 100.0
        w_pct = max(0.8, ((t1 - t0) / dur) * 100.0)
        color = get_category_color_hex(str(iv["class_label"]))
        title = html.escape(f"{iv['class_label']} [{t0:.1f}s - {t1:.1f}s]")
        rects.append(
            f'<rect x="{x_pct:.2f}%" y="8" width="{w_pct:.2f}%" height="18" rx="3" '
            f'fill="{color}" fill-opacity="0.85"><title>{title}</title></rect>'
        )

    return (
        '<div style="width:100%;margin:4px 0 10px 0;">'
        '<svg width="100%" height="34" xmlns="http://www.w3.org/2000/svg" '
        'style="background:#161922;border:1px solid #2b3142;border-radius:6px;">'
        + "".join(rects)
        + f'<line x1="{playhead_pct:.2f}%" y1="2" x2="{playhead_pct:.2f}%" y2="32" '
        'stroke="#FFFFFF" stroke-width="2" />'
        "</svg></div>"
    )


def _run_offline_indexing(
    video_path: str,
    video_slug: str,
    regime: str,
    cfg: PipelineConfig,
    existing_retriever: Optional[TwoStageRetriever],
    text_enc: TextEncoder,
) -> None:
    if existing_retriever is not None:
        existing_retriever.close()
    st.cache_resource.clear()

    t0 = time.perf_counter()
    progress = st.sidebar.progress(0.0, text="Starting adaptive keyframe ingestion...")

    target_index_dir = Path(cfg.index_dir) / video_slug
    target_thumb_dir = Path(cfg.thumbnails_dir) / video_slug

    stream = stream_keyframe_batches(video_path, cfg)

    def _on_batch(batch_num: int, total_kf: int) -> None:
        pct = min(0.75, 0.1 + 0.05 * batch_num)
        progress.progress(pct, text=f"Detected batch {batch_num} ({total_kf} keyframes)...")

    use_clip = text_enc.backend == "open_clip"
    vocab = REGIME_QUERIES.get(regime) or [
        q for qs in REGIME_QUERIES.values() for q in qs
    ]
    unique_vocab = list(dict.fromkeys(vocab))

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
            on_batch_done=_on_batch,
        )

    stats = stream.stats
    if stats is None:
        raise RuntimeError("Ingestion did not produce IngestStats.")

    progress.progress(0.85, text="Merging temporal intervals & encoding crops...")
    intervals, dets_by_frame = build_temporal_intervals(
        frame_detections=frame_detections,
        video_id=stats.video_id,
        fps=stats.fps,
        cfg=cfg,
        thumbnails_dir=str(target_thumb_dir),
        crop_encoder=text_enc.encode_image_crops if use_clip else None,
        label_encoder=text_enc.encode if use_clip else None,
    )

    progress.progress(0.95, text="Writing Component B Faiss + memmap index...")
    elapsed_sec = max(time.perf_counter() - t0, 1e-6)
    extra_stats = {
        "processing_time_sec": round(elapsed_sec, 4),
        "fps_effective": round(stats.total_frames / elapsed_sec, 2),
        "skimming_ratio": round(stats.duration_sec / elapsed_sec, 2),
        "profile": cfg.profile,
        "detector": (
            f"{cfg.yolo_model} ({'ONNX' if cfg.yolo_use_onnx else 'PT'})"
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
    progress.progress(1.0, text=f"Indexed {len(intervals)} intervals.")


def _render_benchmark_tab(
    cfg: PipelineConfig,
    selected_video: Optional[Dict[str, str]],
) -> None:
    st.subheader("Automated Benchmark & Table 3.3 Ablation (Chapter 5)")

    c1, c2, c3, c4 = st.columns(4)
    exp_type = c1.selectbox(
        "Experiment",
        options=["4-Way Table 3.3 Ablation", "Baselines & tau Sweep"],
        index=0,
    )
    scope = c2.selectbox(
        "Dataset Scope",
        options=["Selected Video", "Regime Subset"],
        index=0,
    )
    bench_backend = c3.selectbox(
        "Detector Backend",
        options=["Active Profile Backend", "Offline Mock"],
        index=0,
    )
    auto_mad = c4.checkbox("Self-adaptive frame skip", value=cfg.auto_calibrate_mad)

    r1, r2, r3 = st.columns([1, 1, 2])
    warmup = int(r1.number_input("Warmup runs", min_value=0, max_value=3, value=0, step=1))
    timed = int(r2.number_input("Timed runs", min_value=1, max_value=5, value=1, step=1))
    tau_sweep_text = r3.text_input(
        "tau_motion sweep (Baselines mode)",
        value="1,2,4,8,12,16",
        disabled=(exp_type != "Baselines & tau Sweep"),
    )

    can_run = selected_video is not None or scope == "Regime Subset"
    if st.button("Run Benchmark", type="primary", disabled=not can_run):
        backend = "mock" if bench_backend == "Offline Mock" else cfg.backend
        bench_cfg = replace(cfg, auto_calibrate_mad=bool(auto_mad), save_thumbnails=False)
        clips: List[Dict[str, object]] = []
        if scope == "Selected Video" and selected_video is not None:
            clips = [make_clip_meta(selected_video["path"], group=selected_video.get("regime", "single"))]
            if selected_video.get("regime"):
                clips[0]["regime"] = selected_video["regime"]
        else:
            reg = selected_video["regime"] if selected_video is not None else None
            grouped = scan_corpus_dir(cfg.datasets_dir, regime=reg, duration="30s")
            for reg_map in grouped.values():
                for items in reg_map.values():
                    clips.extend(items)

        if not clips:
            st.error(f"No clips found under {cfg.datasets_dir} for the chosen scope.")
        else:
            with st.spinner(f"Running {exp_type} on {len(clips)} clip(s)..."):
                try:
                    if exp_type == "4-Way Table 3.3 Ablation":
                        rows = run_corpus_ablation(
                            clips=clips,
                            cfg=bench_cfg,
                            backend=backend,
                            out_dir="outputs/benchmark",
                            warmup_runs=warmup,
                            timed_runs=timed,
                        )
                    else:
                        sweep = [
                            float(x.strip())
                            for x in tau_sweep_text.split(",")
                            if x.strip()
                        ] or None
                        rows = run_baselines(
                            clips=clips,
                            cfg=bench_cfg,
                            backend=backend,
                            out_dir="outputs/benchmark",
                            warmup_runs=warmup,
                            timed_runs=timed,
                            tau_sweep=sweep,
                        )
                    st.session_state["bench_rows"] = rows
                    st.session_state["bench_exp"] = exp_type
                except Exception as exc:
                    st.error(f"Benchmark failed: {exc}")

    rows = st.session_state.get("bench_rows")
    if not rows:
        st.caption("Click **Run Benchmark** to compute throughput, frame reduction, query latency, and recall.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    label_col = "scenario" if "scenario" in df.columns else "method"
    chart_df = df.set_index(label_col)

    g1, g2 = st.columns(2)
    with g1:
        st.caption("Effective Processing Speed (`fps_effective`)")
        st.bar_chart(chart_df[["fps_effective"]])
        st.caption("Query Latency (`t_query_ms`)")
        st.bar_chart(chart_df[["t_query_ms"]])
    with g2:
        st.caption("Frame Reduction (`r_drop_pct`)")
        st.bar_chart(chart_df[["r_drop_pct"]])
        st.caption("Retrieval Quality (`precision`, `recall`, `f1`)")
        st.bar_chart(chart_df[["precision", "recall", "f1"]])

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="benchmark_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download JSON",
        data=json.dumps(rows, indent=2).encode("utf-8"),
        file_name="benchmark_results.json",
        mime="application/json",
        use_container_width=True,
    )


def main() -> None:
    saved_ui = _load_ui_settings()

    # Apply pending timestamp jump BEFORE widget instantiation
    if "pending_timestamp" in st.session_state:
        st.session_state["current_timestamp"] = float(
            st.session_state.pop("pending_timestamp")
        )
    st.session_state.setdefault("current_timestamp", 0.0)
    st.session_state.setdefault("last_query_ms", None)
    st.session_state.setdefault("last_response", None)
    st.session_state.setdefault("last_query_key", None)
    st.session_state.setdefault("health_status", None)
    st.session_state.setdefault("auto_checked_url", None)

    default_profile = str(saved_ui.get("profile", "normal"))
    default_profile_idx = KEY_TO_PROFILE_IDX.get(default_profile, 0)
    default_yolo_model = str(saved_ui.get("yolo_model", "yolo26s.pt"))
    default_yolo_idx = YOLO_MODELS.index(default_yolo_model) if default_yolo_model in YOLO_MODELS else 0
    default_yolo_conf = float(saved_ui.get("yolo_conf", 0.30))
    default_colab_url = str(saved_ui.get("colab_url") or os.environ.get("DETIC_API_URL", ""))

    # ---------------- Left Sidebar ----------------
    with st.sidebar:
        st.header("Runtime Profile")

        profile_label = st.radio(
            "Execution Mode",
            options=PROFILE_OPTIONS,
            index=default_profile_idx,
        )
        profile_key = PROFILE_TO_KEY[profile_label]

        selected_model = st.selectbox(
            "YOLO26 Model",
            options=YOLO_MODELS,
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
                if st.session_state["health_status"] is not None:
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
            st.caption("Active detector: local `YOLO26` ONNX Runtime (`cpu`, auto-cached)")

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

        videos = _discover_dataset_videos(cfg.datasets_dir)
        if videos:
            labels = [v["label"] for v in videos]
            selected_label = st.selectbox("Dataset Video", options=labels, index=0)
            selected_video = next(v for v in videos if v["label"] == selected_label)
        else:
            st.error(f"No .mp4 videos found under {cfg.datasets_dir}")
            selected_video = None

        if selected_video is not None:
            if st.session_state.get("active_video_path") != selected_video["path"]:
                st.session_state["active_video_path"] = selected_video["path"]
                st.session_state["current_timestamp"] = 0.0
                st.session_state["last_response"] = None
                st.session_state["last_query_ms"] = None
                st.session_state["last_query_key"] = None

        index_dir = (
            _resolve_index_dir(cfg, selected_video["slug"])
            if selected_video is not None
            else Path(cfg.index_dir)
        )
        has_index = (index_dir / "faiss.index").exists() and (index_dir / "metadata.pkl").exists()

        retriever: Optional[TwoStageRetriever] = None
        if has_index:
            retriever = load_cached_retriever(
                index_dir=str(index_dir),
                mtime_token=_index_mtime_token(index_dir),
                colab_url=cfg.colab_url,
                nprobe=cfg.nprobe,
                embed_dim=cfg.embed_dim,
            )

        if st.button(
            "Run Offline Indexing",
            type="primary",
            use_container_width=True,
            disabled=(selected_video is None),
        ):
            if selected_video is not None:
                try:
                    _run_offline_indexing(
                        video_path=selected_video["path"],
                        video_slug=selected_video["slug"],
                        regime=selected_video.get("regime", ""),
                        cfg=cfg,
                        existing_retriever=retriever,
                        text_enc=text_enc,
                    )
                    st.session_state["last_response"] = None
                    st.session_state["last_query_key"] = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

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

        st.divider()

        sort_mode = st.segmented_control(
            "Sort Detected Objects",
            options=["Alphabetical", "Chronological"],
            default="Alphabetical",
        )
        sort_mode = sort_mode or "Alphabetical"

        filter_text = st.text_input(
            "Filter Detected Objects",
            value="",
            placeholder="Substring filter...",
        ).strip().lower()

        st.caption("Detected Categories")
        active_categories: Set[str] = set()
        cat_items: List[Dict[str, Any]] = []
        if retriever is not None and retriever.metadata:
            cat_items = _summarize_categories(retriever.metadata)
            display_cats = list(cat_items)
            if sort_mode == "Alphabetical":
                display_cats.sort(key=lambda c: c["label"])
            else:
                display_cats.sort(key=lambda c: (c["first_seen"], c["label"]))

            if filter_text:
                display_cats = [c for c in display_cats if filter_text in c["label"]]

            with st.container(height=340):
                if not display_cats:
                    st.caption("No matching categories.")
                for item in display_cats:
                    lbl = item["label"]
                    c_col, p_col = st.columns([4, 1.4])
                    checked = c_col.checkbox(
                        lbl,
                        value=True,
                        key=f"cat_{selected_video['slug'] if selected_video else 'default'}_{lbl}",
                    )
                    p_col.markdown(
                        f'<div style="text-align:right;padding-top:4px;">'
                        f'<span style="background:{item["color"]}22;color:{item["color"]};'
                        f'border:1px solid {item["color"]};border-radius:10px;'
                        f'padding:1px 7px;font-size:0.75rem;font-weight:600;">'
                        f'{item["count"]}</span></div>',
                        unsafe_allow_html=True,
                    )
                    if checked:
                        active_categories.add(lbl)
        else:
            with st.container(height=340):
                st.info("Run Offline Indexing or select an indexed video to view categories.")

    # ---------------- Main Canvas ----------------
    st.title("Efficient Video Object Search")

    # 4 Telemetry Cards
    ingest_stats = retriever.ingest_stats if retriever is not None else {}
    r_drop = ingest_stats.get("r_drop_pct")
    r_drop_str = f"{float(r_drop):.1f}%" if r_drop is not None else "N/A"
    det_reg = ingest_stats.get("detected_regime")
    r_drop_delta = str(det_reg) if det_reg else None
    fps_eff = ingest_stats.get("fps_effective")
    skim_r = ingest_stats.get("skimming_ratio")
    fps_str = f"{float(fps_eff):.1f} fps" if fps_eff is not None else "N/A"
    skim_str = f"{float(skim_r):.2f}x" if skim_r is not None else None
    q_ms = st.session_state.get("last_query_ms")
    q_ms_str = f"{float(q_ms):.2f} ms" if q_ms is not None else "N/A"
    num_intervals = len(retriever.metadata) if retriever is not None else 0
    idx_type = ingest_stats.get("index_type")

    t_col1, t_col2, t_col3, t_col4 = st.columns(4, gap="medium")
    with t_col1:
        with st.container(border=True):
            st.metric("Frame Reduction", r_drop_str, delta=r_drop_delta)
    with t_col2:
        with st.container(border=True):
            st.metric("Effective FPS / Skim", fps_str, delta=skim_str)
    with t_col3:
        with st.container(border=True):
            st.metric("Query Latency", q_ms_str)
    with t_col4:
        with st.container(border=True):
            st.metric("Indexed Intervals", str(num_intervals), delta=idx_type)

    tab_search, tab_bench = st.tabs(
        ["Search & Visual Verification", "Benchmark & Ablation (Ch. 5)"]
    )

    with tab_search:
        sorted_by_count = sorted(cat_items, key=lambda c: (-c["count"], c["label"]))
        option_labels = [
            f"{c['label']} ({c['count']} interval{'s' if c['count'] != 1 else ''})"
            for c in sorted_by_count
        ]
        option_to_class = {
            opt: c["label"] for opt, c in zip(option_labels, sorted_by_count)
        }

        s_col1, s_col2 = st.columns([4.5, 1], gap="small")
        selected_opt = s_col1.selectbox(
            "Select Detected Object",
            options=(["All detected objects"] + option_labels) if option_labels else ["No objects indexed yet"],
            index=0,
            disabled=(retriever is None or not option_labels),
            label_visibility="collapsed",
        )
        find_clicked = s_col2.button(
            "Find",
            type="primary",
            use_container_width=True,
            disabled=(retriever is None or not option_labels),
        )

        if retriever is not None and option_labels:
            query_key = f"{index_dir}:{selected_opt}:{cfg.tau_sim}:{cfg.alpha}"
            if selected_opt in option_to_class and (
                find_clicked or st.session_state.get("last_query_key") != query_key
            ):
                target_cls = option_to_class[selected_opt]
                resp = retriever.retrieve(
                    target_cls,
                    tau_sim=cfg.tau_sim,
                    alpha=cfg.alpha,
                )
                st.session_state["last_response"] = resp
                st.session_state["last_query_ms"] = resp.t_query_ms
                st.session_state["last_query_key"] = query_key
            elif selected_opt == "All detected objects" and (
                find_clicked or st.session_state.get("last_query_key") != query_key
            ):
                all_results = [
                    RetrievalResult(
                        vec_id=int(vid),
                        v_id=str(m["v_id"]),
                        class_label=str(m["class_label"]),
                        t_start=float(m["t_start"]),
                        t_end=float(m["t_end"]),
                        duration=float(m["duration"]),
                        confidence=float(m["s"]),
                        cosine_sim=1.0,
                        rerank_score=float(m["s"]),
                        p_thumb=str(m["p_thumb"]),
                    )
                    for vid, m in retriever.metadata.items()
                ]
                all_results.sort(key=lambda r: r.t_start)
                st.session_state["last_response"] = RetrievalResponse(
                    query_text="All detected objects",
                    results=all_results,
                    t_query_ms=0.0,
                    shortlist_size=len(all_results),
                    index_type=retriever.index_type,
                )
                st.session_state["last_query_ms"] = 0.0
                st.session_state["last_query_key"] = query_key

        with st.expander("Custom Open-Vocabulary Text Query (Thesis Mode)", expanded=False):
            q_col, btn_col = st.columns([5, 1], gap="small")
            query_text = q_col.text_input(
                "Custom Text Query",
                value="",
                placeholder="Type an arbitrary phrase (e.g., red backpack, person sitting)...",
                label_visibility="collapsed",
            )
            custom_clicked = btn_col.button(
                "Search Text",
                use_container_width=True,
                disabled=(retriever is None),
            )
            if custom_clicked and retriever is not None and query_text.strip():
                resp = retriever.retrieve(
                    query_text.strip(),
                    tau_sim=cfg.tau_sim,
                    alpha=cfg.alpha,
                )
                st.session_state["last_response"] = resp
                st.session_state["last_query_ms"] = resp.t_query_ms
                st.session_state["last_query_key"] = f"custom:{query_text.strip()}"
                st.rerun()

        if selected_video is None:
            st.warning("Select a dataset video in the sidebar to begin.")
        else:
            video_path = selected_video["path"]
            duration_sec, fps = _get_video_duration_fps(video_path)
            if ingest_stats.get("duration_sec"):
                duration_sec = float(ingest_stats["duration_sec"])
            if ingest_stats.get("fps"):
                fps = float(ingest_stats["fps"])

            if st.session_state["current_timestamp"] > duration_sec:
                st.session_state["current_timestamp"] = 0.0

            last_resp: Optional[RetrievalResponse] = st.session_state.get("last_response")
            results: List[RetrievalResult] = last_resp.results if last_resp is not None else []

            left_col, right_col = st.columns([2.2, 1], gap="large")

            with left_col:
                dets_by_frame = retriever.detections_by_frame if retriever is not None else {}
                try:
                    annotated_rgb = get_annotated_frame(
                        video_path=video_path,
                        timestamp_sec=float(st.session_state["current_timestamp"]),
                        active_categories=active_categories,
                        detections_by_frame=dets_by_frame,
                        fps=fps,
                    )
                    st.image(annotated_rgb, use_container_width=True)
                except Exception as exc:
                    st.error(f"Could not render frame: {exc}")

                current_ts = st.slider(
                    "Frame Scrubber (seconds)",
                    min_value=0.0,
                    max_value=max(0.1, float(duration_sec)),
                    step=0.1,
                    key="current_timestamp",
                )

                timeline_intervals: List[Dict[str, Any]]
                if results:
                    timeline_intervals = [
                        {
                            "class_label": r.class_label,
                            "t_start": r.t_start,
                            "t_end": r.t_end,
                        }
                        for r in results
                    ]
                elif retriever is not None and retriever.metadata:
                    timeline_intervals = [
                        {
                            "class_label": m["class_label"],
                            "t_start": m["t_start"],
                            "t_end": m["t_end"],
                        }
                        for m in retriever.metadata.values()
                        if str(m.get("class_label", "")).strip().lower() in active_categories
                    ]
                else:
                    timeline_intervals = []

                st.markdown(
                    _render_timeline_svg(duration_sec, current_ts, timeline_intervals),
                    unsafe_allow_html=True,
                )

                with st.expander("Play Raw Video Clip"):
                    st.video(video_path, start_time=int(current_ts))

            with right_col:
                st.subheader("Retrieval Results")
                with st.container(height=540):
                    if last_resp is None:
                        st.caption("Index a video and choose a detected object to view ranked intervals.")
                    elif not results:
                        st.info(f"No intervals matched '{last_resp.query_text}' above tau_sim={cfg.tau_sim}.")
                    else:
                        for idx, res in enumerate(results):
                            with st.container(border=True):
                                color_hex = get_category_color_hex(res.class_label)
                                st.markdown(
                                    f'<span style="color:{color_hex};font-weight:700;">'
                                    f'{html.escape(res.class_label)}</span> '
                                    f'<code>[{res.t_start:.2f}s - {res.t_end:.2f}s]</code>',
                                    unsafe_allow_html=True,
                                )
                                st.caption(f"Conf: {res.confidence:.2f} | Sim: {res.cosine_sim:.2f} | Dur: {res.duration:.1f}s")
                                if res.p_thumb and Path(res.p_thumb).exists():
                                    st.image(res.p_thumb, use_container_width=True)
                                mm_ss = _format_mm_ss(res.t_start)
                                if st.button(
                                    f"Jump to {mm_ss}",
                                    key=f"jump_{res.vec_id}_{idx}",
                                    use_container_width=True,
                                ):
                                    st.session_state["pending_timestamp"] = float(res.t_start)
                                    st.rerun()

    with tab_bench:
        _render_benchmark_tab(cfg, selected_video)


if __name__ == "__main__":
    main()
