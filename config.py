from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Tuple


@dataclass
class PipelineConfig:
    """Centralized configuration for all thesis pipeline hyperparameters (Table 3.2 defaults + profiles)."""

    # Runtime profile: "normal" (Local GPU / Colab T4 API) | "cpu" (Full CPU + ONNX Runtime)
    profile: str = "normal"

    # Paths
    datasets_dir: str = "D:/Thesis/Dataset"
    storage_dir: str = "storage"
    index_dir: str = "storage/indexes"
    thumbnails_dir: str = "storage/thumbnails"
    models_dir: str = "models"

    # Ingestion (Ch. 3.3.2)
    decoder_backend: str = "auto"  # "auto" | "opencv" | "decord"
    buffer_size: int = 64
    decoder_threads: int = 4
    batch_size: int = 8  # supports 4 or 8
    static_stride_k: int = 1

    # Component A — Self-Adaptive Keyframe Extraction
    use_mad: bool = True
    auto_calibrate_mad: bool = True
    mad_auto_probe_frames: int = 90
    adaptive_min_gap_sec: float = 0.25  # refractory floor (caps peak to <=4 KF/s)
    adaptive_max_gap_sec: float = 1.5  # soft keepalive for subtle ongoing motion
    adaptive_static_keepalive_sec: float = 2.5  # hard keepalive during idle stretches
    adaptive_window_size: int = 30
    adaptive_use_blur: bool = True
    tau_motion: float = 8.0
    mad_metric: str = "global_mad"  # "global_mad" | "block_max_mad" (when auto_calibrate_mad=False)
    mad_block_grid: Tuple[int, int] = (4, 4)
    mad_downscale_width: Optional[int] = None
    mad_blur_ksize: int = 0
    mad_use_clahe: bool = False
    mad_clahe_clip_limit: float = 2.0
    mad_clahe_tile_grid: Tuple[int, int] = (8, 8)
    mad_max_gap_sec: Optional[float] = None

    # Small-object zoom (opt-in for higher-resolution fixed / low-ego-motion CCTV streams)
    enable_motion_roi_zoom: bool = False
    roi_min_conf: float = 0.45
    roi_padding_ratio: float = 0.35
    roi_max_crops: int = 2
    roi_min_area_ratio: float = 0.005
    roi_max_area_ratio: float = 0.55
    roi_min_source_dim: int = 640
    roi_min_crop_dim: int = 192
    roi_merge_ios: float = 0.75
    enable_still_bg_tiling: bool = False
    bg_tile_grid: Tuple[int, int] = (2, 2)
    bg_tile_overlap: float = 0.20
    bg_tile_refresh_sec: float = 30.0

    # Detection — Default YOLO26 (optional Colab T4 API / Local ONNX / Mock)
    backend: str = "yolo"  # "yolo" | "colab" | "local" | "mock"
    yolo_model: str = "yolo26s.pt"
    yolo_use_onnx: bool = False
    yolo_auto_onnx_on_cpu: bool = True
    yolo_device: str = "auto"  # "auto" | "cpu" | "cuda"
    yolo_imgsz: int = 640
    yolo_conf: float = 0.35
    yolo_conf_low: float = 0.15
    yolo_iou: float = 0.70
    yolo_rect: bool = True
    yolo_adaptive_imgsz: bool = True
    yolo_max_imgsz: int = 864
    use_clip_crop_embeddings: bool = True
    colab_url: str = ""
    c_min: float = 0.15
    nms_iou: float = 0.45
    embed_dim: int = 512
    use_multipart_upload: bool = True
    jpeg_quality: int = 85
    prefetch_workers: int = 2
    local_onnx_provider: str = "auto"  # "auto" | "openvino" | "cpu"

    # Temporal Post-Processing (Ch. 3.3.4 & 3.3.5)
    tau_gap: float = 2.6  # > adaptive_static_keepalive_sec (2.5s) to prevent 25 FPS keepalive splits
    tau_min: float = 0.5
    pad_interval_bounds: bool = True
    single_hit_min_score: float = 0.45
    use_spatial_gating: bool = False
    merge_min_iou: float = 0.15
    merge_min_cos_sim: float = 0.60
    score_weighted_pooling: bool = True
    clip_prompt_template: str = "a photo of a {}"
    clip_prompt_templates: Tuple[str, ...] = (
        "a photo of a {}",
        "a video frame showing a {}",
        "a close-up photo of a {}",
        "a surveillance image of a {}",
        "a blurry photo of a {}",
    )
    clip_center_text: bool = True
    clip_crop_batch_size: int = 32
    clip_crop_top_k: int = 3
    clip_visual_weight: float = 0.6
    save_thumbnails: bool = True
    thumbnail_workers: int = 4
    interpolate_boxes: bool = True

    # Component B — Faiss Vector Indexing
    use_ivfpq: bool = True
    index_mode: str = "auto"  # "auto" | "ivfpq" | "opq_ivfpq" | "ivf_sq8" | "ivf_flat" | "flat"
    nlist: int = 16
    pq_m: int = 8
    pq_nbits: int = 8
    nprobe: int = 4
    flat_fallback_min: int = 256
    allow_legacy_pickle: bool = False

    # Stage 2 Reranking (Eq. 3.6)
    shortlist_k_prime: int = 50
    display_top_k: int = 10
    alpha: float = 0.7
    tau_sim: float = 0.35

    def ensure_dirs(self) -> None:
        """Create configured storage directories if they do not exist."""
        for dir_path in (self.storage_dir, self.index_dir, self.thumbnails_dir, self.models_dir):
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_profile(cls, profile: str = "normal", **overrides: Any) -> "PipelineConfig":
        """Create a PipelineConfig pre-tuned for 'normal' (GPU / Colab T4 API) or 'cpu' (ONNX)."""
        norm = str(profile or "normal").strip().lower()
        if norm == "cpu":
            defaults: dict[str, Any] = {
                "profile": "cpu",
                "backend": "yolo",
                "yolo_model": "yolo26s.pt",
                "yolo_use_onnx": True,
                "yolo_device": "cpu",
                "decoder_threads": 8,
                "batch_size": 1,
            }
        elif norm == "normal":
            colab_url = str(overrides.get("colab_url", "") or "").strip()
            defaults = {
                "profile": "normal",
                "backend": "colab" if colab_url else "yolo",
                "yolo_model": "yolo26s.pt",
                "yolo_use_onnx": False,
                "yolo_device": "auto",
                "decoder_threads": 4,
                "batch_size": 8,
            }
        else:
            raise ValueError(f"Unsupported profile: {profile!r}. Expected 'normal' or 'cpu'.")
        if "c_min" not in overrides:
            defaults["c_min"] = float(overrides.get("yolo_conf", cls.yolo_conf))
        defaults.update(overrides)
        return cls(**defaults)

    def to_dict(self) -> dict:
        """Return configuration fields as a plain dictionary."""
        return asdict(self)
