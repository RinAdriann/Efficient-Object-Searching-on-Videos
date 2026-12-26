"""Core 5-stage open-vocabulary video object search pipeline."""

from pipeline.detector import (
    BaseDetector,
    ColabDeticClient,
    Detection,
    LocalDeticEngine,
    OfflineMockDetector,
    Yolo26Detector,
    build_detector,
    detect_keyframe_stream,
    deterministic_text_embed,
)
from pipeline.indexer import IndexArtifacts, build_and_save_index, close_memmap, set_index_nprobe
from pipeline.ingest import (
    IngestStats,
    KeyframeBatchStream,
    KeyframeItem,
    calibrate_mad_for_video,
    compute_block_max_mad,
    compute_hsv_hist_diff,
    compute_mad,
    stream_keyframe_batches,
)
from pipeline.retriever import (
    LinearRetriever,
    RetrievalResponse,
    RetrievalResult,
    TextEncoder,
    TwoStageRetriever,
    load_retriever,
)
from pipeline.temporal import FrameDetections, TemporalInterval, build_temporal_intervals
from pipeline.visualizer import (
    get_annotated_frame,
    get_category_color_bgr,
    get_category_color_hex,
    render_annotated_video,
)

__all__ = [
    "BaseDetector",
    "ColabDeticClient",
    "Detection",
    "FrameDetections",
    "IndexArtifacts",
    "IngestStats",
    "KeyframeBatchStream",
    "KeyframeItem",
    "LinearRetriever",
    "LocalDeticEngine",
    "OfflineMockDetector",
    "RetrievalResponse",
    "RetrievalResult",
    "TemporalInterval",
    "TextEncoder",
    "TwoStageRetriever",
    "Yolo26Detector",
    "build_and_save_index",
    "build_detector",
    "build_temporal_intervals",
    "calibrate_mad_for_video",
    "close_memmap",
    "compute_block_max_mad",
    "compute_hsv_hist_diff",
    "compute_mad",
    "detect_keyframe_stream",
    "deterministic_text_embed",
    "get_annotated_frame",
    "get_category_color_bgr",
    "get_category_color_hex",
    "load_retriever",
    "render_annotated_video",
    "set_index_nprobe",
    "stream_keyframe_batches",
]
