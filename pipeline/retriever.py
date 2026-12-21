from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import pickle
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import faiss
import numpy as np

from config import PipelineConfig
from pipeline.detector import ColabDeticClient, deterministic_text_embed
from pipeline.indexer import close_memmap, set_index_nprobe

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Single ranked temporal interval returned by TwoStageRetriever."""

    vec_id: int
    v_id: str
    class_label: str
    t_start: float
    t_end: float
    duration: float
    confidence: float
    cosine_sim: float
    rerank_score: float
    p_thumb: str


@dataclass
class RetrievalResponse:
    """Complete two-stage retrieval response including measured query latency."""

    query_text: str
    results: List[RetrievalResult]
    t_query_ms: float
    shortlist_size: int
    index_type: str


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


class TextEncoder:
    """Encodes English text queries into L2-normalized 512-D embeddings."""

    def __init__(
        self,
        cfg: PipelineConfig,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
    ) -> None:
        self.cfg = cfg
        self.embed_dim = int(cfg.embed_dim)
        self.backend = "uninitialized"
        self._model: Any = None
        self._tokenizer: Any = None
        self._preprocess: Any = None
        self._torch: Any = None
        self._colab_client: Optional[ColabDeticClient] = None
        self._init_backend(model_name=model_name, pretrained=pretrained)

    def _init_backend(self, model_name: str, pretrained: str) -> None:
        try:
            import open_clip
            import torch

            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device="cpu",
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._torch = torch
            self.backend = "open_clip"
            return
        except Exception as exc:
            logger.debug("open_clip unavailable (%s); checking fallbacks.", exc)

        if self.cfg.colab_url.strip():
            self._colab_client = ColabDeticClient(
                colab_url=self.cfg.colab_url,
                c_min=self.cfg.c_min,
                nms_iou=self.cfg.nms_iou,
                embed_dim=self.embed_dim,
            )
            self.backend = "colab_api"
            return

        self.backend = "hash_fallback"
        logger.warning(
            "open_clip is not installed and colab_url is empty; using deterministic "
            "hash_fallback text encoder."
        )

    def encode(self, text: str) -> np.ndarray:
        """Encode a single English text query into an L2-normalized float32 vector."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(self.embed_dim, dtype=np.float32)

        if self.backend == "open_clip":
            tokens = self._tokenizer([cleaned])
            with self._torch.no_grad():
                feats = self._model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            return _l2_normalize(feats[0].cpu().numpy(), self.embed_dim)

        if self.backend == "colab_api" and self._colab_client is not None:
            vecs = self._colab_client.encode_text([cleaned])
            return _l2_normalize(vecs[0], self.embed_dim)

        # Deterministic offline fallback when open-clip-torch is absent.
        return deterministic_text_embed(cleaned, self.embed_dim)

    def encode_image_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Encode BGR object crops via CLIP image encoder into L2-normalized (N, embed_dim) vectors."""
        if not crops_bgr:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        if self.backend == "open_clip" and self._preprocess is not None and self._model is not None:
            import cv2
            from PIL import Image

            tensors = []
            for crop in crops_bgr:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                tensors.append(self._preprocess(Image.fromarray(rgb)))
            batch = self._torch.stack(tensors, dim=0)
            with self._torch.no_grad():
                feats = self._model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            arr = feats.cpu().numpy().astype(np.float32)
            return np.stack([_l2_normalize(row, self.embed_dim) for row in arr], axis=0)

        return np.zeros((len(crops_bgr), self.embed_dim), dtype=np.float32)


class TwoStageRetriever:
    """Online Component B retriever: Stage 1 Faiss ANNS + Stage 2 memmap reranking."""

    def __init__(
        self,
        cfg: PipelineConfig,
        index_dir: Optional[str] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.cfg = cfg
        self.index_dir = Path(index_dir or cfg.index_dir)
        self.embed_dim = int(cfg.embed_dim)

        faiss_path = self.index_dir / "faiss.index"
        meta_path = self.index_dir / "metadata.pkl"
        mmap_path = self.index_dir / "embeddings.mmap"
        dets_path = self.index_dir / "detections_by_frame.pkl"
        stats_path = self.index_dir / "ingest_stats.json"

        self._index = faiss.read_index(str(faiss_path))
        set_index_nprobe(self._index, int(cfg.nprobe))

        with open(meta_path, "rb") as f:
            self.metadata: Dict[int, Dict[str, Any]] = pickle.load(f)

        self.detections_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        if dets_path.exists():
            with open(dets_path, "rb") as f:
                self.detections_by_frame = pickle.load(f)

        self.ingest_stats: Dict[str, Any] = {}
        if stats_path.exists():
            with open(stats_path, "r", encoding="utf-8") as f:
                self.ingest_stats = json.load(f)

        self.num_vectors = int(self._index.ntotal)
        self.index_type = str(
            self.ingest_stats.get("index_type", type(self._index).__name__)
        )

        self._embeddings_mmap: Optional[np.memmap] = None
        if self.num_vectors > 0 and mmap_path.exists() and mmap_path.stat().st_size > 0:
            self._embeddings_mmap = np.memmap(
                str(mmap_path),
                dtype=np.float32,
                mode="r",
                shape=(self.num_vectors, self.embed_dim),
            )

        self._text_encoder_obj: Optional[TextEncoder] = None
        if text_encoder is not None:
            self._encode_fn = text_encoder
        else:
            self._text_encoder_obj = TextEncoder(cfg)
            self._encode_fn = self._text_encoder_obj.encode

    def __enter__(self) -> "TwoStageRetriever":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the read-only memmap file handle cleanly on Windows."""
        if self._embeddings_mmap is not None:
            mm = self._embeddings_mmap
            self._embeddings_mmap = None
            close_memmap(mm)

    def retrieve(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        shortlist_k_prime: Optional[int] = None,
        tau_sim: Optional[float] = None,
        alpha: Optional[float] = None,
        query_embedding: Optional[np.ndarray] = None,
        recall_mode: bool = False,
    ) -> RetrievalResponse:
        """Execute Stage 1 Faiss ANNS + Stage 2 uncompressed memmap reranking."""
        t0 = time.perf_counter()

        k_display = int(top_k if top_k is not None else self.cfg.display_top_k)
        k_prime = int(
            shortlist_k_prime
            if shortlist_k_prime is not None
            else self.cfg.shortlist_k_prime
        )
        sim_thresh = float(tau_sim if tau_sim is not None else self.cfg.tau_sim)
        alpha_val = float(alpha if alpha is not None else self.cfg.alpha)

        if self.num_vectors == 0 or self._embeddings_mmap is None or (not recall_mode and (k_display <= 0 or k_prime <= 0)):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query_text=query_text,
                results=[],
                t_query_ms=elapsed_ms,
                shortlist_size=0,
                index_type=self.index_type,
            )

        q_vec = (
            _l2_normalize(query_embedding, self.embed_dim)
            if query_embedding is not None
            else _l2_normalize(self._encode_fn(query_text), self.embed_dim)
        )
        q_mat = np.ascontiguousarray(q_vec[None, :], dtype=np.float32)

        # In recall_mode, expand shortlist dynamically to corpus size so Stage 1 does not cap Recall.
        actual_k_prime = self.num_vectors if recall_mode else min(k_prime, self.num_vectors)
        _, raw_ids = self._index.search(q_mat, actual_k_prime)

        shortlist_ids: List[int] = []
        seen: set[int] = set()
        for raw_id in raw_ids[0]:
            vid = int(raw_id)
            if 0 <= vid < self.num_vectors and vid not in seen and vid in self.metadata:
                seen.add(vid)
                shortlist_ids.append(vid)

        if not shortlist_ids:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query_text=query_text,
                results=[],
                t_query_ms=elapsed_ms,
                shortlist_size=0,
                index_type=self.index_type,
            )

        # Stage 2: read uncompressed vectors ONLY for shortlisted IDs
        shortlist_vecs = np.asarray(self._embeddings_mmap[shortlist_ids], dtype=np.float32)
        cosine_sims = shortlist_vecs @ q_vec

        reranked: List[RetrievalResult] = []
        for idx, vid in enumerate(shortlist_ids):
            cos_sim = float(cosine_sims[idx])
            if cos_sim < sim_thresh:
                continue
            meta = self.metadata[vid]
            conf = float(meta["s"])
            rerank_score = alpha_val * cos_sim + (1.0 - alpha_val) * conf
            reranked.append(
                RetrievalResult(
                    vec_id=vid,
                    v_id=str(meta["v_id"]),
                    class_label=str(meta["class_label"]),
                    t_start=float(meta["t_start"]),
                    t_end=float(meta["t_end"]),
                    duration=float(meta["duration"]),
                    confidence=conf,
                    cosine_sim=cos_sim,
                    rerank_score=rerank_score,
                    p_thumb=str(meta["p_thumb"]),
                )
            )

        reranked.sort(key=lambda r: r.rerank_score, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResponse(
            query_text=query_text,
            results=reranked if recall_mode else reranked[:k_display],
            t_query_ms=elapsed_ms,
            shortlist_size=len(shortlist_ids),
            index_type=self.index_type,
        )


class LinearRetriever:
    """Exact linear-scan baseline retriever for Table 3.3 Base and Base + A ablation scenarios."""

    def __init__(
        self,
        cfg: PipelineConfig,
        index_dir: Optional[str] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.cfg = cfg
        self.index_dir = Path(index_dir or cfg.index_dir)
        self.embed_dim = int(cfg.embed_dim)
        self.index_type = "Linear"

        meta_path = self.index_dir / "metadata.pkl"
        mmap_path = self.index_dir / "embeddings.mmap"
        dets_path = self.index_dir / "detections_by_frame.pkl"
        stats_path = self.index_dir / "ingest_stats.json"

        with open(meta_path, "rb") as f:
            self.metadata: Dict[int, Dict[str, Any]] = pickle.load(f)

        self.detections_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        if dets_path.exists():
            with open(dets_path, "rb") as f:
                self.detections_by_frame = pickle.load(f)

        self.ingest_stats: Dict[str, Any] = {}
        if stats_path.exists():
            with open(stats_path, "r", encoding="utf-8") as f:
                self.ingest_stats = json.load(f)

        self.num_vectors = len(self.metadata)
        self._embeddings_mmap: Optional[np.memmap] = None
        if self.num_vectors > 0 and mmap_path.exists() and mmap_path.stat().st_size > 0:
            self._embeddings_mmap = np.memmap(
                str(mmap_path),
                dtype=np.float32,
                mode="r",
                shape=(self.num_vectors, self.embed_dim),
            )

        self._text_encoder_obj: Optional[TextEncoder] = None
        if text_encoder is not None:
            self._encode_fn = text_encoder
        else:
            self._text_encoder_obj = TextEncoder(cfg)
            self._encode_fn = self._text_encoder_obj.encode

    def __enter__(self) -> "LinearRetriever":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the read-only memmap file handle cleanly on Windows."""
        if self._embeddings_mmap is not None:
            mm = self._embeddings_mmap
            self._embeddings_mmap = None
            close_memmap(mm)

    def retrieve(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        shortlist_k_prime: Optional[int] = None,
        tau_sim: Optional[float] = None,
        alpha: Optional[float] = None,
        query_embedding: Optional[np.ndarray] = None,
        recall_mode: bool = False,
    ) -> RetrievalResponse:
        """Run exact linear dot-product scan over all stored embeddings with Eq. 3.6 reranking."""
        _ = shortlist_k_prime
        t0 = time.perf_counter()

        k_display = int(top_k if top_k is not None else self.cfg.display_top_k)
        sim_thresh = float(tau_sim if tau_sim is not None else self.cfg.tau_sim)
        alpha_val = float(alpha if alpha is not None else self.cfg.alpha)

        if self.num_vectors == 0 or self._embeddings_mmap is None or (not recall_mode and k_display <= 0):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query_text=query_text,
                results=[],
                t_query_ms=elapsed_ms,
                shortlist_size=0,
                index_type=self.index_type,
            )

        q_vec = (
            _l2_normalize(query_embedding, self.embed_dim)
            if query_embedding is not None
            else _l2_normalize(self._encode_fn(query_text), self.embed_dim)
        )

        all_vecs = np.asarray(self._embeddings_mmap, dtype=np.float32)
        cosine_sims = all_vecs @ q_vec

        reranked: List[RetrievalResult] = []
        for vid in range(self.num_vectors):
            meta = self.metadata.get(vid)
            if meta is None:
                continue
            cos_sim = float(cosine_sims[vid])
            if cos_sim < sim_thresh:
                continue
            conf = float(meta["s"])
            rerank_score = alpha_val * cos_sim + (1.0 - alpha_val) * conf
            reranked.append(
                RetrievalResult(
                    vec_id=vid,
                    v_id=str(meta["v_id"]),
                    class_label=str(meta["class_label"]),
                    t_start=float(meta["t_start"]),
                    t_end=float(meta["t_end"]),
                    duration=float(meta["duration"]),
                    confidence=conf,
                    cosine_sim=cos_sim,
                    rerank_score=rerank_score,
                    p_thumb=str(meta["p_thumb"]),
                )
            )

        reranked.sort(key=lambda r: r.rerank_score, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResponse(
            query_text=query_text,
            results=reranked if recall_mode else reranked[:k_display],
            t_query_ms=elapsed_ms,
            shortlist_size=self.num_vectors,
            index_type=self.index_type,
        )


def load_retriever(
    cfg: PipelineConfig,
    index_dir: Optional[str] = None,
    text_encoder: Optional[Callable[[str], np.ndarray]] = None,
) -> TwoStageRetriever:
    """Construct and return a TwoStageRetriever for the configured index directory."""
    return TwoStageRetriever(
        cfg=cfg,
        index_dir=index_dir,
        text_encoder=text_encoder,
    )
