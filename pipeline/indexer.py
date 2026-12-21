from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import pickle
from typing import Any, Dict, Optional, Sequence

import faiss
import numpy as np

from config import PipelineConfig
from pipeline.ingest import IngestStats
from pipeline.temporal import TemporalInterval


@dataclass
class IndexArtifacts:
    """File paths and summary metadata produced by Component B indexing."""

    index_dir: str
    faiss_index_path: str
    embeddings_mmap_path: str
    metadata_path: str
    detections_by_frame_path: str
    ingest_stats_path: str
    index_type: str
    num_vectors: int
    embed_dim: int


def close_memmap(mm: Optional[np.memmap]) -> None:
    """Explicitly flush and release a numpy memmap handle for Windows 11 file safety."""
    if mm is None:
        return
    try:
        if getattr(mm, "mode", "r") != "r":
            mm.flush()
    except Exception:
        pass
    raw_mmap = getattr(mm, "_mmap", None)
    if raw_mmap is not None:
        try:
            raw_mmap.close()
        except Exception:
            pass
    del mm
    gc.collect()


def set_index_nprobe(index: Any, nprobe: int) -> None:
    """Apply nprobe safely across IndexIVF* and IndexPreTransform (e.g. OPQ + IVF-PQ)."""
    probe = max(1, int(nprobe))
    if hasattr(index, "nprobe"):
        index.nprobe = probe
        return
    if isinstance(index, faiss.IndexPreTransform):
        try:
            faiss.ParameterSpace().set_index_parameter(index, "nprobe", probe)
        except Exception:
            pass


def _write_embeddings_mmap(
    mmap_path: Path,
    vectors: np.ndarray,
    embed_dim: int,
) -> None:
    """Write float32 embeddings to memmap and close the handle immediately."""
    num_vectors = int(vectors.shape[0])
    if num_vectors == 0:
        mmap_path.write_bytes(b"")
        return

    mm = np.memmap(
        str(mmap_path),
        dtype=np.float32,
        mode="w+",
        shape=(num_vectors, embed_dim),
    )
    try:
        mm[:] = vectors
        mm.flush()
    finally:
        close_memmap(mm)


def _normalize_matrix(
    intervals: Sequence[TemporalInterval],
    embed_dim: int,
) -> np.ndarray:
    if not intervals:
        return np.zeros((0, embed_dim), dtype=np.float32)

    rows = []
    for iv in intervals:
        vec = np.asarray(iv.embedding, dtype=np.float32).reshape(-1)
        if vec.size < embed_dim:
            padded = np.zeros(embed_dim, dtype=np.float32)
            padded[: vec.size] = vec
            vec = padded
        elif vec.size > embed_dim:
            vec = vec[:embed_dim]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        rows.append(vec)
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32)


def _build_faiss_index(
    vectors: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[Any, str]:
    """Construct the requested Faiss index mode with safe small-corpus fallback and no under-training."""
    embed_dim = int(cfg.embed_dim)
    num_vectors = int(vectors.shape[0])
    nlist = int(cfg.nlist)
    pq_m = int(cfg.pq_m)
    pq_nbits = int(cfg.pq_nbits)
    nprobe = int(cfg.nprobe)

    # Faiss recommends >=39 training vectors per IVF centroid to avoid under-training warnings.
    effective_nlist = max(1, min(nlist, num_vectors // 39)) if num_vectors >= 39 else 1
    effective_nprobe = max(1, min(nprobe, effective_nlist))
    min_ivf = max(4 * effective_nlist, int(cfg.flat_fallback_min))
    min_ivfpq = max(min_ivf, 1 << pq_nbits)

    mode = str(getattr(cfg, "index_mode", "auto")).strip().lower()
    if not cfg.use_ivfpq or mode == "flat":
        index = faiss.IndexFlatIP(embed_dim)
        if num_vectors > 0:
            index.add(vectors)
        return index, "IndexFlatIP"

    if mode == "auto":
        if num_vectors < min_ivf:
            resolved = "flat"
        elif num_vectors < 10000:
            resolved = "ivf_sq8"
        else:
            resolved = "opq_ivfpq"
    else:
        resolved = mode

    if resolved == "opq_ivfpq" and num_vectors >= min_ivfpq:
        # Keep OPQ output dimension < num_vectors to avoid rank-deficient SVD crashes in OpenBLAS on Windows.
        if num_vectors > embed_dim:
            opq_dim = embed_dim
        else:
            opq_dim = max(pq_m, (min(embed_dim, 64) // pq_m) * pq_m)
        spec = f"OPQ{pq_m}_{opq_dim},IVF{effective_nlist},PQ{pq_m}"
        index = faiss.index_factory(embed_dim, spec, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
        set_index_nprobe(index, effective_nprobe)
        return index, "OPQ+IndexIVFPQ"

    if resolved == "ivfpq" and num_vectors >= min_ivfpq:
        quantizer = faiss.IndexFlatIP(embed_dim)
        index = faiss.IndexIVFPQ(
            quantizer,
            embed_dim,
            effective_nlist,
            pq_m,
            pq_nbits,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(vectors)
        index.add(vectors)
        set_index_nprobe(index, effective_nprobe)
        return index, "IndexIVFPQ"

    if resolved == "ivf_sq8" and num_vectors >= min_ivf:
        quantizer = faiss.IndexFlatIP(embed_dim)
        index = faiss.IndexIVFScalarQuantizer(
            quantizer,
            embed_dim,
            effective_nlist,
            faiss.ScalarQuantizer.QT_8bit,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(vectors)
        index.add(vectors)
        set_index_nprobe(index, effective_nprobe)
        return index, "IndexIVFSQ8"

    if resolved == "ivf_flat" and num_vectors >= min_ivf:
        quantizer = faiss.IndexFlatIP(embed_dim)
        index = faiss.IndexIVFFlat(
            quantizer,
            embed_dim,
            effective_nlist,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(vectors)
        index.add(vectors)
        set_index_nprobe(index, effective_nprobe)
        return index, "IndexIVFFlat"

    index = faiss.IndexFlatIP(embed_dim)
    if num_vectors > 0:
        index.add(vectors)
    return index, "IndexFlatIP"


def build_and_save_index(
    intervals: Sequence[TemporalInterval],
    detections_by_frame: Dict[int, list],
    ingest_stats: IngestStats,
    cfg: PipelineConfig,
    output_dir: Optional[str] = None,
    extra_stats: Optional[Dict[str, Any]] = None,
) -> IndexArtifacts:
    """Build Component B dual storage (embeddings.mmap + Faiss index) and save metadata."""
    target_dir = Path(output_dir or cfg.index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    embed_dim = int(cfg.embed_dim)
    num_vectors = len(intervals)
    vectors = _normalize_matrix(intervals, embed_dim=embed_dim)

    mmap_path = target_dir / "embeddings.mmap"
    _write_embeddings_mmap(mmap_path, vectors, embed_dim=embed_dim)

    index, index_type = _build_faiss_index(vectors, cfg)
    faiss_index_path = target_dir / "faiss.index"
    faiss.write_index(index, str(faiss_index_path))

    metadata: Dict[int, Dict[str, Any]] = {}
    for fallback_id, iv in enumerate(intervals):
        vec_id = int(iv.vec_id) if iv.vec_id is not None else fallback_id
        metadata[vec_id] = {
            "v_id": iv.v_id,
            "class_label": iv.class_label,
            "t_start": float(iv.t_start),
            "t_end": float(iv.t_end),
            "duration": float(iv.duration),
            "s": float(iv.s),
            "p_thumb": str(iv.p_thumb),
        }

    metadata_path = target_dir / "metadata.pkl"
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

    dets_path = target_dir / "detections_by_frame.pkl"
    with open(dets_path, "wb") as f:
        pickle.dump(dict(detections_by_frame), f, protocol=pickle.HIGHEST_PROTOCOL)

    stats_payload = asdict(ingest_stats)
    stats_payload.update(
        {
            "index_type": index_type,
            "num_vectors": num_vectors,
            "embed_dim": embed_dim,
        }
    )
    if extra_stats:
        stats_payload.update(extra_stats)

    stats_path = target_dir / "ingest_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    return IndexArtifacts(
        index_dir=str(target_dir),
        faiss_index_path=str(faiss_index_path),
        embeddings_mmap_path=str(mmap_path),
        metadata_path=str(metadata_path),
        detections_by_frame_path=str(dets_path),
        ingest_stats_path=str(stats_path),
        index_type=index_type,
        num_vectors=num_vectors,
        embed_dim=embed_dim,
    )
