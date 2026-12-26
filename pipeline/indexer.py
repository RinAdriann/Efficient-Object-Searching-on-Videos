from dataclasses import asdict, dataclass
import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import faiss
import numpy as np

from config import PipelineConfig
from pipeline.ingest import IngestStats
from pipeline.temporal import TemporalInterval
from pipeline.utils import l2_normalize

logger = logging.getLogger(__name__)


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
    except Exception as exc:
        logger.debug("memmap flush skipped: %s", exc)
    raw_mmap = getattr(mm, "_mmap", None)
    if raw_mmap is not None:
        try:
            raw_mmap.close()
        except Exception as exc:
            logger.debug("memmap close skipped: %s", exc)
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
        except Exception as exc:
            logger.debug("Unable to set nprobe=%d on IndexPreTransform: %s", probe, exc)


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


def _pick_pq_m(embed_dim: int, requested_m: int) -> int:
    """Return the largest divisor of embed_dim that is <= requested_m."""
    cap = max(1, min(embed_dim, int(requested_m)))
    for m in range(cap, 0, -1):
        if embed_dim % m == 0:
            return m
    return 1


def _normalize_matrix(
    intervals: Sequence[TemporalInterval],
    embed_dim: int,
) -> np.ndarray:
    if not intervals:
        return np.zeros((0, embed_dim), dtype=np.float32)

    rows = [l2_normalize(iv.embedding, embed_dim) for iv in intervals]
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32)


def _build_faiss_index(
    vectors: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[Any, str]:
    """Construct the requested Faiss index mode with safe small-corpus fallback and no under-training."""
    embed_dim = int(cfg.embed_dim)
    num_vectors = int(vectors.shape[0])
    nlist = int(cfg.nlist)
    pq_m = _pick_pq_m(embed_dim, int(cfg.pq_m))
    pq_nbits = int(cfg.pq_nbits)
    nprobe = int(cfg.nprobe)

    mode = str(getattr(cfg, "index_mode", "auto")).strip().lower()
    if not cfg.use_ivfpq or mode == "flat":
        index = faiss.IndexFlatIP(embed_dim)
        if num_vectors > 0:
            index.add(vectors)
        return index, "IndexFlatIP"

    # Scale nlist with sqrt(N) in auto mode while keeping >=39 training vectors per centroid.
    if mode == "auto" and num_vectors > 0:
        target_nlist = max(nlist, int(round(np.sqrt(float(num_vectors)))))
    else:
        target_nlist = nlist
    effective_nlist = max(1, min(target_nlist, num_vectors // 39)) if num_vectors >= 39 else 1

    if mode == "auto":
        effective_nprobe = max(1, min(max(nprobe, effective_nlist // 4), effective_nlist))
    else:
        effective_nprobe = max(1, min(nprobe, effective_nlist))

    min_ivf = max(4 * effective_nlist, int(cfg.flat_fallback_min))
    min_pq_recommended = 39 * (1 << pq_nbits)
    min_ivfpq = max(min_ivf, 1 << pq_nbits)

    if mode == "auto":
        if num_vectors < min_ivf:
            resolved = "flat"
        elif num_vectors < max(10000, min_pq_recommended):
            resolved = "ivf_sq8"
        else:
            resolved = "opq_ivfpq"
    else:
        resolved = mode

    effective_pq_nbits = pq_nbits
    if resolved in ("opq_ivfpq", "ivfpq") and num_vectors < min_pq_recommended:
        effective_pq_nbits = min(pq_nbits, 4)
        min_eff_pq = 39 * (1 << effective_pq_nbits)
        if num_vectors < min_eff_pq:
            logger.warning(
                "PQ training set (%d vectors) is below Faiss guideline of %d points for nbits=%d.",
                num_vectors,
                min_eff_pq,
                effective_pq_nbits,
            )

    if resolved == "opq_ivfpq" and num_vectors >= min_ivfpq:
        # Keep OPQ output dimension < num_vectors to avoid rank-deficient SVD crashes in OpenBLAS on Windows.
        if num_vectors > embed_dim:
            opq_dim = embed_dim
        else:
            opq_dim = max(pq_m, (min(embed_dim, 64) // pq_m) * pq_m)
        spec = f"OPQ{pq_m}_{opq_dim},IVF{effective_nlist},PQ{pq_m}x{effective_pq_nbits}"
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
            effective_pq_nbits,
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

    # Assign sequential 0..N-1 metadata keys matching Faiss insertion order.
    metadata: Dict[str, Dict[str, Any]] = {}
    for row_id, iv in enumerate(intervals):
        metadata[str(row_id)] = {
            "v_id": iv.v_id,
            "class_label": iv.class_label,
            "t_start": float(iv.t_start),
            "t_end": float(iv.t_end),
            "duration": float(iv.duration),
            "s": float(iv.s),
            "p_thumb": str(iv.p_thumb),
            "hit_count": int(iv.hit_count),
            "peak_frame_idx": int(iv.peak_frame_idx),
            "peak_score": float(iv.peak_score),
        }

    metadata_path = target_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f)

    serializable_dets: Dict[str, list] = {}
    for frame_k, dets in detections_by_frame.items():
        serializable_dets[str(int(frame_k))] = [
            {
                "class_label": str(d.get("class_label", "")),
                "bbox": [int(v) for v in d.get("bbox", (0, 0, 0, 0))[:4]],
                "score": float(d.get("score", 0.0)),
            }
            for d in dets
        ]
    dets_path = target_dir / "detections_by_frame.json"
    with open(dets_path, "w", encoding="utf-8") as f:
        json.dump(serializable_dets, f)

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
