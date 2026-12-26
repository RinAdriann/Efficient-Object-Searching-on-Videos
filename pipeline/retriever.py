from dataclasses import dataclass
import json
import logging
from pathlib import Path
import pickle
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import faiss
import numpy as np

from config import PipelineConfig
from pipeline.detector import ColabDeticClient, deterministic_text_embed
from pipeline.indexer import close_memmap, set_index_nprobe
from pipeline.utils import l2_normalize as _l2_normalize

logger = logging.getLogger(__name__)
_TEXT_CACHE_MAX = 512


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
    t_encode_ms: float = 0.0
    t_search_ms: float = 0.0


def _load_int_key_dict(
    json_path: Path,
    pkl_path: Path,
    allow_legacy_pickle: bool = False,
) -> Dict[int, Any]:
    """Load JSON dict with integer keys; optional legacy pickle fallback is disabled by default."""
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            return {int(k): v for k, v in raw.items()}
        return {}
    if pkl_path.exists():
        if not allow_legacy_pickle:
            logger.warning(
                "Refusing to load legacy pickle file %s (set allow_legacy_pickle=True only for trusted files).",
                pkl_path,
            )
            return {}
        logger.warning("Loading deprecated legacy pickle metadata from %s.", pkl_path)
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
        if isinstance(raw, dict):
            return {int(k): v for k, v in raw.items()}
    return {}


def _letterbox_square_rgb(
    rgb: np.ndarray,
    fill_rgb: tuple[int, int, int] = (122, 116, 104),
) -> np.ndarray:
    """Pad an RGB crop symmetrically to a square so CLIP does not chop off aspect edges."""
    h, w = rgb.shape[:2]
    if h == w:
        return rgb
    side = max(h, w)
    canvas = np.empty((side, side, 3), dtype=np.uint8)
    canvas[:] = fill_rgb
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off : y_off + h, x_off : x_off + w] = rgb
    return canvas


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
        self._device = "cpu"
        self._model: Any = None
        self._tokenizer: Any = None
        self._preprocess: Any = None
        self._torch: Any = None
        self._colab_client: Optional[ColabDeticClient] = None
        self._text_cache: Dict[str, np.ndarray] = {}
        self._baseline_vec: Optional[np.ndarray] = None
        self._templates: tuple[str, ...] = self._resolve_templates()
        self._init_backend(model_name=model_name, pretrained=pretrained)

    def _resolve_templates(self) -> tuple[str, ...]:
        single = str(getattr(self.cfg, "clip_prompt_template", "a photo of a {}") or "").strip()
        raw_multi = getattr(self.cfg, "clip_prompt_templates", None)
        if single and single != "a photo of a {}":
            return (single,)
        if raw_multi:
            cleaned = tuple(str(t).strip() for t in raw_multi if str(t).strip())
            if cleaned:
                return cleaned
        return (single or "a photo of a {}",)

    def _encode_open_clip_raw(self, cleaned_text: str) -> np.ndarray:
        """Encode text using the configured prompt template ensemble (before optional centering)."""
        lower = cleaned_text.lower()
        if lower.startswith(("a photo of", "an image of", "a video frame", "a close-up", "a surveillance", "a blurry")):
            prompts = [cleaned_text]
        else:
            prompts = [tpl.format(cleaned_text) for tpl in self._templates]
        tokens = self._tokenizer(prompts).to(self._device)
        with self._torch.inference_mode():
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            mean_feat = feats.mean(dim=0)
        return _l2_normalize(mean_feat.cpu().numpy(), self.embed_dim)

    def _init_backend(self, model_name: str, pretrained: str) -> None:
        try:
            import open_clip
            import torch

            try:
                torch.classes.__path__ = []
            except Exception:
                pass

            profile = str(getattr(self.cfg, "profile", "normal")).strip().lower()
            req_dev = str(getattr(self.cfg, "yolo_device", "auto")).strip().lower()
            if torch.cuda.is_available() and profile != "cpu" and req_dev != "cpu":
                device = "cuda"
            else:
                device = "cpu"

            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=device,
                force_quick_gelu=(str(pretrained).strip().lower() == "openai"),
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._torch = torch
            self._device = device
            self.backend = "open_clip"
            if bool(getattr(self.cfg, "clip_center_text", True)):
                self._baseline_vec = self._encode_open_clip_raw("object").copy()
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
        """Encode a single English text query into an L2-normalized float32 vector (cached)."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(self.embed_dim, dtype=np.float32)

        cache_key = cleaned.lower()
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            return cached

        if self.backend == "open_clip":
            raw_vec = self._encode_open_clip_raw(cleaned)
            if self._baseline_vec is not None:
                vec = _l2_normalize(raw_vec - self._baseline_vec, self.embed_dim).copy()
            else:
                vec = raw_vec.copy()
        elif self.backend == "colab_api" and self._colab_client is not None:
            vecs = self._colab_client.encode_text([cleaned])
            vec = _l2_normalize(vecs[0], self.embed_dim).copy()
        else:
            # Deterministic offline fallback when open-clip-torch is absent.
            vec = deterministic_text_embed(cleaned, self.embed_dim).copy()

        vec.flags.writeable = False
        if len(self._text_cache) >= _TEXT_CACHE_MAX:
            oldest_key = next(iter(self._text_cache))
            self._text_cache.pop(oldest_key, None)
        self._text_cache[cache_key] = vec
        return vec

    def encode_image_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Encode letterboxed BGR object crops via CLIP in mini-batches."""
        if not crops_bgr:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        if self.backend == "open_clip" and self._preprocess is not None and self._model is not None:
            import cv2
            from PIL import Image

            batch_size = max(1, int(getattr(self.cfg, "clip_crop_batch_size", 32)))
            chunks: List[np.ndarray] = []
            for start in range(0, len(crops_bgr), batch_size):
                sub_crops = crops_bgr[start : start + batch_size]
                tensors = []
                for crop in sub_crops:
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    sq_rgb = _letterbox_square_rgb(rgb)
                    tensors.append(self._preprocess(Image.fromarray(sq_rgb)))
                batch = self._torch.stack(tensors, dim=0).to(self._device)
                with self._torch.inference_mode():
                    feats = self._model.encode_image(batch)
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                arr = feats.cpu().numpy().astype(np.float32)
                chunks.append(
                    np.stack([_l2_normalize(row, self.embed_dim) for row in arr], axis=0)
                )
            return np.vstack(chunks).astype(np.float32, copy=False)

        return np.zeros((len(crops_bgr), self.embed_dim), dtype=np.float32)


class _BaseRetriever:
    """Shared artifact loading, memmap lifecycle, and Eq. 3.6 reranking helper."""

    def __init__(
        self,
        cfg: PipelineConfig,
        index_dir: Optional[str] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
        num_vectors_override: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.index_dir = Path(index_dir or cfg.index_dir)
        self.embed_dim = int(cfg.embed_dim)

        mmap_path = self.index_dir / "embeddings.mmap"
        stats_path = self.index_dir / "ingest_stats.json"
        allow_legacy_pkl = bool(getattr(cfg, "allow_legacy_pickle", False))
        self.metadata: Dict[int, Dict[str, Any]] = _load_int_key_dict(
            self.index_dir / "metadata.json",
            self.index_dir / "metadata.pkl",
            allow_legacy_pickle=allow_legacy_pkl,
        )
        self.detections_by_frame: Dict[int, List[Dict[str, Any]]] = _load_int_key_dict(
            self.index_dir / "detections_by_frame.json",
            self.index_dir / "detections_by_frame.pkl",
            allow_legacy_pickle=allow_legacy_pkl,
        )

        self.ingest_stats: Dict[str, Any] = {}
        if stats_path.exists():
            with open(stats_path, "r", encoding="utf-8") as f:
                self.ingest_stats = json.load(f)

        self.num_vectors = (
            int(num_vectors_override) if num_vectors_override is not None else len(self.metadata)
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

    def __enter__(self) -> Any:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the read-only memmap file handle cleanly on Windows."""
        if self._embeddings_mmap is not None:
            mm = self._embeddings_mmap
            self._embeddings_mmap = None
            close_memmap(mm)

    def _build_reranked(
        self,
        ids: Sequence[int],
        cosine_sims: Sequence[float] | np.ndarray,
        sim_thresh: float,
        alpha_val: float,
    ) -> List[RetrievalResult]:
        reranked: List[RetrievalResult] = []
        one_minus_alpha = 1.0 - alpha_val
        for idx, vid in enumerate(ids):
            cos_sim = float(cosine_sims[idx])
            if cos_sim < sim_thresh:
                continue
            meta = self.metadata.get(vid)
            if meta is None:
                continue
            conf = float(meta["s"])
            rerank_score = alpha_val * cos_sim + one_minus_alpha * conf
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
        return reranked


class TwoStageRetriever(_BaseRetriever):
    """Online Component B retriever: Stage 1 Faiss ANNS + Stage 2 memmap reranking."""

    def __init__(
        self,
        cfg: PipelineConfig,
        index_dir: Optional[str] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        faiss_path = Path(index_dir or cfg.index_dir) / "faiss.index"
        self._index = faiss.read_index(str(faiss_path))
        set_index_nprobe(self._index, int(cfg.nprobe))
        self._is_exact_flat = isinstance(self._index, faiss.IndexFlatIP)
        super().__init__(
            cfg=cfg,
            index_dir=index_dir,
            text_encoder=text_encoder,
            num_vectors_override=int(self._index.ntotal),
        )
        self.index_type = str(
            self.ingest_stats.get("index_type", type(self._index).__name__)
        )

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

        needs_mmap = not self._is_exact_flat
        if (
            self.num_vectors == 0
            or (needs_mmap and self._embeddings_mmap is None)
            or (not recall_mode and (k_display <= 0 or k_prime <= 0))
        ):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query_text=query_text,
                results=[],
                t_query_ms=elapsed_ms,
                shortlist_size=0,
                index_type=self.index_type,
                t_encode_ms=0.0,
                t_search_ms=elapsed_ms,
            )

        t_enc_0 = time.perf_counter()
        q_vec = (
            _l2_normalize(query_embedding, self.embed_dim)
            if query_embedding is not None
            else _l2_normalize(self._encode_fn(query_text), self.embed_dim)
        )
        t_encode_ms = (time.perf_counter() - t_enc_0) * 1000.0 if query_embedding is None else 0.0

        t_search_0 = time.perf_counter()
        q_mat = np.ascontiguousarray(q_vec[None, :], dtype=np.float32)

        # In recall_mode, expand shortlist dynamically to corpus size so Stage 1 does not cap Recall.
        actual_k_prime = self.num_vectors if recall_mode else min(k_prime, self.num_vectors)
        raw_scores, raw_ids = self._index.search(q_mat, actual_k_prime)

        shortlist_ids: List[int] = []
        flat_scores: List[float] = []
        seen: set[int] = set()
        for pos, raw_id in enumerate(raw_ids[0]):
            vid = int(raw_id)
            if 0 <= vid < self.num_vectors and vid not in seen and vid in self.metadata:
                seen.add(vid)
                shortlist_ids.append(vid)
                if self._is_exact_flat:
                    flat_scores.append(float(raw_scores[0][pos]))

        if not shortlist_ids:
            t_search_ms = (time.perf_counter() - t_search_0) * 1000.0
            return RetrievalResponse(
                query_text=query_text,
                results=[],
                t_query_ms=t_encode_ms + t_search_ms,
                shortlist_size=0,
                index_type=self.index_type,
                t_encode_ms=t_encode_ms,
                t_search_ms=t_search_ms,
            )

        if self._is_exact_flat:
            # IndexFlatIP already returns exact uncompressed inner products; skip memmap read.
            reranked = self._build_reranked(shortlist_ids, flat_scores, sim_thresh, alpha_val)
            shortlist_count = len(shortlist_ids)
        else:
            # Stage 2: sort IDs for page-cache locality and read uncompressed vectors ONLY for shortlist.
            sorted_ids = sorted(shortlist_ids)
            assert self._embeddings_mmap is not None
            shortlist_vecs = np.asarray(self._embeddings_mmap[sorted_ids], dtype=np.float32)
            cosine_sims = shortlist_vecs @ q_vec
            reranked = self._build_reranked(sorted_ids, cosine_sims, sim_thresh, alpha_val)
            shortlist_count = len(sorted_ids)

        t_search_ms = (time.perf_counter() - t_search_0) * 1000.0

        return RetrievalResponse(
            query_text=query_text,
            results=reranked if recall_mode else reranked[:k_display],
            t_query_ms=t_encode_ms + t_search_ms,
            shortlist_size=shortlist_count,
            index_type=self.index_type,
            t_encode_ms=t_encode_ms,
            t_search_ms=t_search_ms,
        )


class LinearRetriever(_BaseRetriever):
    """Exact linear-scan baseline retriever for Table 3.3 Base and Base + A ablation scenarios."""

    def __init__(
        self,
        cfg: PipelineConfig,
        index_dir: Optional[str] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.index_type = "Linear"
        super().__init__(cfg=cfg, index_dir=index_dir, text_encoder=text_encoder)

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
                t_encode_ms=0.0,
                t_search_ms=elapsed_ms,
            )

        t_enc_0 = time.perf_counter()
        q_vec = (
            _l2_normalize(query_embedding, self.embed_dim)
            if query_embedding is not None
            else _l2_normalize(self._encode_fn(query_text), self.embed_dim)
        )
        t_encode_ms = (time.perf_counter() - t_enc_0) * 1000.0 if query_embedding is None else 0.0

        t_search_0 = time.perf_counter()
        chunk_size = 4096
        cosine_sims = np.empty(self.num_vectors, dtype=np.float32)
        for start in range(0, self.num_vectors, chunk_size):
            end = min(self.num_vectors, start + chunk_size)
            cosine_sims[start:end] = self._embeddings_mmap[start:end] @ q_vec

        reranked = self._build_reranked(range(self.num_vectors), cosine_sims, sim_thresh, alpha_val)
        t_search_ms = (time.perf_counter() - t_search_0) * 1000.0

        return RetrievalResponse(
            query_text=query_text,
            results=reranked if recall_mode else reranked[:k_display],
            t_query_ms=t_encode_ms + t_search_ms,
            shortlist_size=self.num_vectors,
            index_type=self.index_type,
            t_encode_ms=t_encode_ms,
            t_search_ms=t_search_ms,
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
