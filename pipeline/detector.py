from abc import ABC, abstractmethod
import base64
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlsplit, urlunsplit

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from config import PipelineConfig

DEFAULT_TIMEOUT_SEC = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SEC = 1.0
DEFAULT_JPEG_QUALITY = 85
TUNNEL_HEADERS = {"ngrok-skip-browser-warning": "true"}


@dataclass
class Detection:
    """Single object detection with label, integer xyxy bbox, confidence score, and L2-normalized embedding."""

    class_label: str
    bbox: Tuple[int, int, int, int]
    score: float
    embedding: np.ndarray


class BaseDetector(ABC):
    """Unified abstract interface for Colab GPU API, local CPU, and offline mock detectors."""

    @abstractmethod
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Run object detection on a mini-batch of BGR uint8 frames."""

    @abstractmethod
    def health_check(self) -> Tuple[bool, str]:
        """Return (is_healthy, status_message) for this detector backend."""

    def close(self) -> None:
        """Release any open sessions or native resources."""
        return None

    def __enter__(self) -> "BaseDetector":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def deterministic_text_embed(text: str, embed_dim: int = 512) -> np.ndarray:
    """Deterministic L2-normalized embedding shared by OfflineMockDetector and TextEncoder.hash_fallback."""
    vec = np.zeros(embed_dim, dtype=np.float32)
    words = re.findall(r"[a-z0-9]+", text.strip().lower()) or [text.strip().lower()]
    for token in words:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for idx in range(0, len(digest), 4):
            bucket = int.from_bytes(digest[idx : idx + 2], "little") % embed_dim
            sign = 1.0 if (digest[idx + 2] % 2 == 0) else -1.0
            vec[bucket] += sign
    return _l2_normalize(vec, embed_dim=embed_dim)


def _l2_normalize(vec: np.ndarray, embed_dim: int = 512) -> np.ndarray:
    """Return a 1D L2-normalized float32 vector of exact shape (embed_dim,)."""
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


def _compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Compute intersection-over-union between two xyxy bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _apply_nms(dets: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    """Apply greedy per-class Non-Maximum Suppression."""
    if not dets:
        return []
    by_cls: Dict[str, List[Detection]] = {}
    for det in dets:
        by_cls.setdefault(det.class_label, []).append(det)

    kept: List[Detection] = []
    for cls_dets in by_cls.values():
        ordered = sorted(cls_dets, key=lambda d: d.score, reverse=True)
        selected: List[Detection] = []
        for cand in ordered:
            if all(_compute_iou(cand.bbox, s.bbox) < iou_threshold for s in selected):
                selected.append(cand)
        kept.extend(selected)
    return kept


def _extract_patch_embedding(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    embed_dim: int = 512,
) -> np.ndarray:
    """Fallback deterministic L2-normalized patch embedding when backend omits embeddings."""
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w, int(bbox[2])))
    y2 = max(y1 + 1, min(h, int(bbox[3])))
    crop = cv2.resize(frame[y1:y2, x1:x2], (16, 16), interpolation=cv2.INTER_AREA)
    flat = (crop.astype(np.float32) / 255.0).reshape(-1)
    if flat.size < embed_dim:
        reps = int(np.ceil(embed_dim / max(1, flat.size)))
        vec = np.tile(flat, reps)[:embed_dim]
    else:
        vec = flat[:embed_dim]
    return _l2_normalize(vec, embed_dim=embed_dim)


def _encode_frame_jpeg(frame: np.ndarray, jpeg_quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """JPEG-encode a BGR frame and return raw bytes."""
    ok, buf = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise ValueError("Failed to JPEG-encode BGR frame.")
    return buf.tobytes()


def _encode_frame_b64(frame: np.ndarray, jpeg_quality: int = DEFAULT_JPEG_QUALITY) -> str:
    """JPEG-encode a BGR frame and return a base64 ASCII string."""
    return base64.b64encode(_encode_frame_jpeg(frame, jpeg_quality)).decode("ascii")


def _split_url_and_token(
    raw_url: str,
    explicit_token: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Separate optional ?token=... query parameter from a tunnel base URL."""
    cleaned = raw_url.strip()
    if not cleaned:
        return "", explicit_token
    parts = urlsplit(cleaned)
    query_tokens = parse_qs(parts.query).get("token", [])
    token = explicit_token or (query_tokens[0] if query_tokens else None)
    base_url = urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))
    return base_url, token


class ColabDeticClient(BaseDetector):
    """Persistent HTTP client calling the Colab GPU Detic FastAPI server."""

    def __init__(
        self,
        colab_url: str = "",
        c_min: float = 0.15,
        nms_iou: float = 0.45,
        embed_dim: int = 512,
        api_token: Optional[str] = None,
        vocabulary: Optional[Sequence[str]] = None,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_sec: float = DEFAULT_RETRY_BACKOFF_SEC,
        use_multipart_upload: bool = True,
        pool_size: int = 4,
    ) -> None:
        raw_url = (colab_url or os.environ.get("DETIC_API_URL", "")).strip()
        env_token = api_token or os.environ.get("DETIC_API_TOKEN")
        self.base_url, self.api_token = _split_url_and_token(raw_url, explicit_token=env_token)
        self.c_min = float(c_min)
        self.nms_iou = float(nms_iou)
        self.embed_dim = int(embed_dim)
        self.vocabulary: Optional[List[str]] = (
            [v.strip().lower() for v in vocabulary if v.strip()] if vocabulary else None
        )
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.use_multipart_upload = bool(use_multipart_upload)
        self._multipart_supported: bool = self.use_multipart_upload

        self._session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=max(1, int(pool_size)),
            pool_maxsize=max(1, int(pool_size)),
        )
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    def close(self) -> None:
        """Close the persistent HTTP session and connection pool."""
        self._session.close()

    def _auth_args(self) -> Tuple[Dict[str, str], Dict[str, str]]:
        headers = dict(TUNNEL_HEADERS)
        params: Dict[str, str] = {}
        if self.api_token:
            params["token"] = self.api_token
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers, params

    def health_check(self) -> Tuple[bool, str]:
        """Check Colab Detic server status via GET /health."""
        if not self.base_url:
            return False, "Colab URL is not configured."
        headers, params = self._auth_args()
        try:
            resp = self._session.get(
                f"{self.base_url}/health",
                headers=headers,
                params=params or None,
                timeout=min(10.0, self.timeout_sec),
            )
            resp.raise_for_status()
            data = resp.json()
            model_name = data.get("model", "detic")
            device = data.get("device", "unknown")
            return True, f"Healthy ({model_name} on {device})"
        except (requests.RequestException, ValueError) as exc:
            return False, f"Health check failed: {exc}"

    def _post_with_retry(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST JSON payload over the persistent session with exponential backoff retries."""
        if not self.base_url:
            raise ValueError(
                "Colab URL is not configured. Set cfg.colab_url or DETIC_API_URL."
            )
        headers, params = self._auth_args()
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.post(
                    url,
                    json=payload,
                    headers=headers,
                    params=params or None,
                    timeout=self.timeout_sec,
                )
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        raise RuntimeError(
            f"Colab Detic POST /{endpoint.lstrip('/')} failed after "
            f"{self.max_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def _post_multipart_with_retry(
        self,
        endpoint: str,
        jpeg_blobs: List[bytes],
    ) -> Optional[Dict[str, Any]]:
        """POST raw binary JPEG blobs as multipart/form-data; returns None on 404/405 fallback."""
        if not self.base_url:
            raise ValueError(
                "Colab URL is not configured. Set cfg.colab_url or DETIC_API_URL."
            )
        headers, params = self._auth_args()
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        form_data: Dict[str, str] = {
            "c_min": str(self.c_min),
            "nms_iou": str(self.nms_iou),
        }
        if self.vocabulary:
            form_data["vocabulary"] = ",".join(self.vocabulary)

        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            files = [
                ("frames", (f"frame_{idx}.jpg", blob, "image/jpeg"))
                for idx, blob in enumerate(jpeg_blobs)
            ]
            try:
                resp = self._session.post(
                    url,
                    data=form_data,
                    files=files,
                    headers=headers,
                    params=params or None,
                    timeout=self.timeout_sec,
                )
                if resp.status_code in (404, 405, 501):
                    self._multipart_supported = False
                    return None
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        raise RuntimeError(
            f"Colab Detic POST /{endpoint.lstrip('/')} failed after "
            f"{self.max_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def _parse_frame_detections(
        self,
        raw_dets: Sequence[Dict[str, Any]],
        frame: np.ndarray,
    ) -> List[Detection]:
        parsed: List[Detection] = []
        for item in raw_dets:
            score = float(item.get("score", 0.0))
            if score < self.c_min:
                continue
            raw_box = item.get("bbox")
            if not raw_box or len(raw_box) < 4:
                continue
            bbox = (
                int(round(float(raw_box[0]))),
                int(round(float(raw_box[1]))),
                int(round(float(raw_box[2]))),
                int(round(float(raw_box[3]))),
            )
            label = str(item.get("class_label") or item.get("label") or "").strip().lower()
            raw_emb = item.get("embedding")
            if raw_emb is not None:
                emb = _l2_normalize(np.asarray(raw_emb, dtype=np.float32), self.embed_dim)
            else:
                emb = _extract_patch_embedding(frame, bbox, self.embed_dim)
            parsed.append(
                Detection(
                    class_label=label,
                    bbox=bbox,
                    score=score,
                    embedding=emb,
                )
            )
        return _apply_nms(parsed, iou_threshold=self.nms_iou)

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Upload frames via binary multipart JPEG (with base64 JSON fallback) and parse detections."""
        if not frames:
            return []

        data: Optional[Dict[str, Any]] = None
        if self._multipart_supported:
            jpeg_blobs = [_encode_frame_jpeg(frame, self.jpeg_quality) for frame in frames]
            data = self._post_multipart_with_retry("detect_batch_multipart", jpeg_blobs)

        if data is None:
            payload: Dict[str, Any] = {
                "frames": [_encode_frame_b64(frame, self.jpeg_quality) for frame in frames],
                "c_min": self.c_min,
                "nms_iou": self.nms_iou,
            }
            if self.vocabulary:
                payload["vocabulary"] = self.vocabulary
            data = self._post_with_retry("detect_batch", payload)

        raw_batch = data.get("detections", [])
        if len(raw_batch) != len(frames):
            raise RuntimeError(
                f"Expected {len(frames)} frame detection lists, got {len(raw_batch)}"
            )
        return [
            self._parse_frame_detections(raw_dets, frame)
            for raw_dets, frame in zip(raw_batch, frames)
        ]

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Encode text queries via POST /encode_text into L2-normalized float32 embeddings."""
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        data = self._post_with_retry("encode_text", {"texts": cleaned})
        raw_embs = data.get("embeddings", [])
        if len(raw_embs) != len(cleaned):
            raise RuntimeError(
                f"Expected {len(cleaned)} text embeddings, got {len(raw_embs)}"
            )
        return np.stack(
            [_l2_normalize(np.asarray(v, dtype=np.float32), self.embed_dim) for v in raw_embs],
            axis=0,
        ).astype(np.float32, copy=False)


class LocalDeticEngine(BaseDetector):
    """Local CPU Detic ResNet-50 wrapper supporting ONNX Runtime (OpenVINO/CPU) and Detectron2."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        vocabulary: Optional[Sequence[str]] = None,
        c_min: float = 0.15,
        nms_iou: float = 0.45,
        embed_dim: int = 512,
        num_threads: int = 4,
        onnx_provider: str = "auto",
    ) -> None:
        raw_path = (model_path or os.environ.get("LOCAL_DETIC_WEIGHTS", "")).strip()
        if not raw_path:
            raise FileNotFoundError(
                "Local Detic weights path is not configured. Provide model_path or set "
                "LOCAL_DETIC_WEIGHTS to a valid Detic ResNet-50 (.onnx or .pth) file, "
                "or switch cfg.backend='colab'."
            )
        weight_path = Path(raw_path)
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Local Detic weights not found at '{weight_path}'. Download Detic "
                "ResNet-50 (.onnx or .pth) weights or switch cfg.backend='colab'."
            )

        self.model_path = weight_path
        self.config_path = config_path or os.environ.get("LOCAL_DETIC_CONFIG")
        self.vocabulary = [v.strip().lower() for v in (vocabulary or []) if v.strip()]
        self.c_min = float(c_min)
        self.nms_iou = float(nms_iou)
        self.embed_dim = int(embed_dim)
        self.num_threads = max(1, int(num_threads))
        self.onnx_provider = str(onnx_provider or "auto").strip().lower()
        self._runtime = "onnx" if weight_path.suffix.lower() == ".onnx" else "detectron2"
        self._session: Any = None
        self._predictor: Any = None
        self._load_runtime()

    def _load_runtime(self) -> None:
        if self._runtime == "onnx":
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            available = set(ort.get_available_providers())
            if self.onnx_provider == "openvino":
                providers = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
            elif self.onnx_provider == "cpu":
                providers = ["CPUExecutionProvider"]
            else:
                providers = [
                    p
                    for p in ("OpenVINOExecutionProvider", "CPUExecutionProvider")
                    if p in available
                ] or ["CPUExecutionProvider"]

            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=providers,
            )
            return

        from detectron2.config import get_cfg  # type: ignore[import-not-found]
        from detectron2.engine import DefaultPredictor  # type: ignore[import-not-found]

        cfg = get_cfg()
        if self.config_path and Path(self.config_path).exists():
            cfg.merge_from_file(self.config_path)
        cfg.MODEL.WEIGHTS = str(self.model_path)
        cfg.MODEL.DEVICE = "cpu"
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.c_min
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = self.nms_iou
        self._predictor = DefaultPredictor(cfg)

    def health_check(self) -> Tuple[bool, str]:
        """Return readiness of the local CPU Detic runtime."""
        ready = self._session is not None or self._predictor is not None
        if ready:
            return True, f"Local Detic CPU ready ({self._runtime}: {self.model_path.name})"
        return False, "Local Detic runtime is not initialized."

    def _parse_raw_outputs(
        self,
        frame: np.ndarray,
        boxes: Any,
        scores: Any,
        class_ids: Any,
        embs: Any,
        sx: float,
        sy: float,
    ) -> List[Detection]:
        dets: List[Detection] = []
        for i, (box, score, cls_idx) in enumerate(zip(boxes, scores, class_ids)):
            conf = float(score)
            if conf < self.c_min:
                continue
            idx = int(cls_idx)
            label = (
                self.vocabulary[idx]
                if 0 <= idx < len(self.vocabulary)
                else f"class_{idx}"
            )
            bbox = (
                int(round(float(box[0]) * sx)),
                int(round(float(box[1]) * sy)),
                int(round(float(box[2]) * sx)),
                int(round(float(box[3]) * sy)),
            )
            if embs is not None and i < len(embs):
                emb = _l2_normalize(np.asarray(embs[i], dtype=np.float32), self.embed_dim)
            else:
                emb = _extract_patch_embedding(frame, bbox, self.embed_dim)
            dets.append(
                Detection(
                    class_label=label,
                    bbox=bbox,
                    score=conf,
                    embedding=emb,
                )
            )
        return _apply_nms(dets, iou_threshold=self.nms_iou)

    def _preprocess_onnx(self, frame: np.ndarray) -> np.ndarray:
        rgb = (
            cv2.cvtColor(cv2.resize(frame, (800, 800)), cv2.COLOR_BGR2RGB).astype(
                np.float32
            )
            / 255.0
        )
        return np.transpose(rgb, (2, 0, 1))

    def _detect_one(self, frame: np.ndarray) -> List[Detection]:
        if self._runtime == "onnx":
            h, w = frame.shape[:2]
            inp = self._preprocess_onnx(frame)[None, ...]
            outputs = self._session.run(
                None,
                {self._session.get_inputs()[0].name: inp},
            )
            boxes, scores, class_ids = outputs[0], outputs[1], outputs[2]
            embs = outputs[3] if len(outputs) > 3 else None
            return self._parse_raw_outputs(frame, boxes, scores, class_ids, embs, w / 800.0, h / 800.0)

        inst = self._predictor(frame)["instances"].to("cpu")
        return self._parse_raw_outputs(
            frame,
            inst.pred_boxes.tensor.numpy(),
            inst.scores.numpy(),
            inst.pred_classes.numpy(),
            None,
            1.0,
            1.0,
        )

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Run batched ONNX inference (falling back to per-frame if the graph expects batch=1)."""
        if not frames:
            return []
        if self._runtime == "onnx" and len(frames) > 1:
            try:
                batch_inp = np.stack([self._preprocess_onnx(f) for f in frames], axis=0)
                outputs = self._session.run(
                    None,
                    {self._session.get_inputs()[0].name: batch_inp},
                )
                batch_boxes, batch_scores, batch_cls = outputs[0], outputs[1], outputs[2]
                batch_embs = outputs[3] if len(outputs) > 3 else None
                results: List[List[Detection]] = []
                for idx, frame in enumerate(frames):
                    h, w = frame.shape[:2]
                    embs_i = batch_embs[idx] if batch_embs is not None else None
                    results.append(
                        self._parse_raw_outputs(
                            frame,
                            batch_boxes[idx],
                            batch_scores[idx],
                            batch_cls[idx],
                            embs_i,
                            w / 800.0,
                            h / 800.0,
                        )
                    )
                return results
            except Exception:
                pass
        return [self._detect_one(frame) for frame in frames]


class Yolo26Detector(BaseDetector):
    """Ultralytics YOLO26 (or YOLOE-26) detector with optional cached ONNX Runtime CPU export."""

    def __init__(
        self,
        model_name: str = "yolo26s.pt",
        device: str = "auto",
        imgsz: int = 640,
        conf: float = 0.30,
        nms_iou: float = 0.45,
        embed_dim: int = 512,
        vocabulary: Optional[Sequence[str]] = None,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
        use_onnx: bool = False,
        models_dir: str = "storage/models",
    ) -> None:
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model_name = str(model_name or "yolo26s.pt").strip()
        req_dev = str(device or "auto").strip().lower()
        if req_dev == "auto":
            try:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        else:
            self.device = req_dev
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self.embed_dim = int(embed_dim)
        self.use_onnx = bool(use_onnx)
        self.models_dir = Path(models_dir)
        self._text_encoder = text_encoder
        self._label_emb_cache: Dict[str, np.ndarray] = {}
        self._is_onnx = False

        lower_name = Path(self.model_name).name.lower()
        is_dynamic_yoloe = lower_name.startswith("yoloe-") and "-pf" not in lower_name

        if self.model_name.lower().endswith(".onnx"):
            self._model = YOLO(self.model_name, task="detect")
            self._is_onnx = True
            return

        if self.use_onnx and self.device == "cpu" and self.model_name.lower().endswith(".pt") and not is_dynamic_yoloe:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            onnx_target = self.models_dir / f"{Path(self.model_name).stem}.onnx"
            if not onnx_target.exists():
                pt_model = YOLO(self.model_name)
                try:
                    exported_path = Path(
                        pt_model.export(format="onnx", imgsz=self.imgsz, dynamic=True)
                    )
                except Exception:
                    exported_path = Path(
                        pt_model.export(format="onnx", imgsz=self.imgsz, dynamic=False)
                    )
                if exported_path.resolve() != onnx_target.resolve():
                    import shutil

                    shutil.move(str(exported_path), str(onnx_target))
            self._model = YOLO(str(onnx_target), task="detect")
            self.model_name = str(onnx_target)
            self._is_onnx = True
            return

        self._model = YOLO(self.model_name)
        if vocabulary and is_dynamic_yoloe and hasattr(self._model, "set_classes"):
            clean_vocab = [v.strip() for v in vocabulary if v.strip()]
            if clean_vocab:
                self._model.set_classes(clean_vocab)

    def _get_label_embedding(self, label: str) -> np.ndarray:
        norm = label.strip().lower()
        cached = self._label_emb_cache.get(norm)
        if cached is not None:
            return cached.copy()
        if self._text_encoder is not None:
            vec = _l2_normalize(self._text_encoder(norm), self.embed_dim)
        else:
            vec = deterministic_text_embed(norm, self.embed_dim)
        self._label_emb_cache[norm] = vec
        return vec.copy()

    def health_check(self) -> Tuple[bool, str]:
        """Return readiness of the local YOLO26 PyTorch or ONNX Runtime model."""
        kind = "YOLO26 ONNX" if self._is_onnx else "YOLO26"
        return True, f"{kind} ready ({Path(self.model_name).name} on {self.device})"

    def _parse_results(self, results: Sequence[Any]) -> List[List[Detection]]:
        batch_out: List[List[Detection]] = []
        for res in results:
            names = getattr(res, "names", None) or getattr(self._model, "names", {})
            boxes = getattr(res, "boxes", None)
            frame_dets: List[Detection] = []
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy()
                for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    cid = int(cls_id)
                    raw_name = names.get(cid, f"class_{cid}") if isinstance(names, dict) else names[cid]
                    label = str(raw_name).strip().lower()
                    bbox = (
                        int(round(float(xyxy[0]))),
                        int(round(float(xyxy[1]))),
                        int(round(float(xyxy[2]))),
                        int(round(float(xyxy[3]))),
                    )
                    frame_dets.append(
                        Detection(
                            class_label=label,
                            bbox=bbox,
                            score=float(score),
                            embedding=self._get_label_embedding(label),
                        )
                    )
            batch_out.append(frame_dets)
        return batch_out

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Run batched YOLO26 inference (with per-frame fallback for static batch=1 ONNX graphs)."""
        if not frames:
            return []
        try:
            results = self._model.predict(
                source=frames,
                conf=self.conf,
                iou=self.nms_iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            return self._parse_results(results)
        except Exception:
            if not self._is_onnx or len(frames) == 1:
                raise
            out: List[List[Detection]] = []
            for frame in frames:
                res = self._model.predict(
                    source=[frame],
                    conf=self.conf,
                    iou=self.nms_iou,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
                out.extend(self._parse_results(res))
            return out


class OfflineMockDetector(BaseDetector):
    """Deterministic detector for offline unit tests and CI smoke benchmarks."""

    def __init__(self, embed_dim: int = 512, sim_latency_ms: float = 0.0) -> None:
        self.embed_dim = int(embed_dim)
        self.sim_latency_ms = max(0.0, float(sim_latency_ms))
        self._embs: Dict[str, np.ndarray] = {
            name: deterministic_text_embed(name, self.embed_dim)
            for name in ("person", "backpack", "suitcase")
        }

    def health_check(self) -> Tuple[bool, str]:
        return True, "OfflineMockDetector ready"

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        if self.sim_latency_ms > 0.0:
            time.sleep((self.sim_latency_ms * len(frames)) / 1000.0)
        batch_out: List[List[Detection]] = []
        for frame in frames:
            h, w = frame.shape[:2]
            mean_val = float(np.mean(frame))
            dets: List[Detection] = [
                Detection(
                    class_label="person",
                    bbox=(int(w * 0.15), int(h * 0.2), int(w * 0.55), int(h * 0.85)),
                    score=0.85,
                    embedding=self._embs["person"].copy(),
                )
            ]
            if mean_val > 40.0:
                dets.append(
                    Detection(
                        class_label="backpack",
                        bbox=(int(w * 0.45), int(h * 0.35), int(w * 0.72), int(h * 0.75)),
                        score=0.72,
                        embedding=self._embs["backpack"].copy(),
                    )
                )
            if mean_val > 110.0:
                dets.append(
                    Detection(
                        class_label="suitcase",
                        bbox=(int(w * 0.6), int(h * 0.5), int(w * 0.9), int(h * 0.9)),
                        score=0.68,
                        embedding=self._embs["suitcase"].copy(),
                    )
                )
            batch_out.append(dets)
        return batch_out


def detect_keyframe_stream(
    stream: Iterable[List[Any]],
    detector: BaseDetector,
    prefetch_workers: int = 2,
    keep_frames: bool = True,
    on_batch_done: Optional[Callable[[int, int], None]] = None,
) -> List[Any]:
    """Overlap CPU decode/MAD with detector calls using a bounded ThreadPoolExecutor window.

    Returns a list of ``pipeline.temporal.FrameDetections`` ordered chronologically.
    """
    from pipeline.temporal import FrameDetections

    workers = max(1, int(prefetch_workers))
    if workers == 1:
        frame_dets: List[FrameDetections] = []
        for batch_num, batch in enumerate(stream, start=1):
            batch_preds = detector.detect_batch([item.bgr_frame for item in batch])
            for item, preds in zip(batch, batch_preds):
                frame_dets.append(
                    FrameDetections(
                        frame_idx=item.frame_idx,
                        detections=preds,
                        bgr_frame=item.bgr_frame if keep_frames else None,
                        pts_sec=item.pts_sec,
                    )
                )
            if on_batch_done is not None:
                on_batch_done(batch_num, len(frame_dets))
        return frame_dets

    max_in_flight = max(2, workers * 2)
    pending: List[Tuple[int, List[Any], Future[List[List[Detection]]]]] = []
    results: List[FrameDetections] = []
    completed_batches = 0

    def _drain_one(entry: Tuple[int, List[Any], Future[List[List[Detection]]]]) -> None:
        nonlocal completed_batches
        _, orig_batch, fut = entry
        batch_preds = fut.result()
        for item, preds in zip(orig_batch, batch_preds):
            results.append(
                FrameDetections(
                    frame_idx=item.frame_idx,
                    detections=preds,
                    bgr_frame=item.bgr_frame if keep_frames else None,
                    pts_sec=item.pts_sec,
                )
            )
        completed_batches += 1
        if on_batch_done is not None:
            on_batch_done(completed_batches, len(results))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_idx, batch in enumerate(stream):
            frames = [item.bgr_frame for item in batch]
            fut = pool.submit(detector.detect_batch, frames)
            pending.append((batch_idx, batch, fut))
            if len(pending) >= max_in_flight:
                _drain_one(pending.pop(0))
        while pending:
            _drain_one(pending.pop(0))

    results.sort(key=lambda fd: fd.frame_idx)
    return results


def build_detector(
    cfg: PipelineConfig,
    text_encoder: Optional[Callable[[str], np.ndarray]] = None,
    vocabulary: Optional[Sequence[str]] = None,
) -> BaseDetector:
    """Instantiate the configured detector backend ('yolo', 'colab', 'local', or 'mock')."""
    backend = str(cfg.backend).strip().lower()
    if backend == "yolo":
        return Yolo26Detector(
            model_name=str(getattr(cfg, "yolo_model", "yolo26s.pt")),
            device=str(getattr(cfg, "yolo_device", "auto")),
            imgsz=int(getattr(cfg, "yolo_imgsz", 640)),
            conf=float(getattr(cfg, "yolo_conf", 0.30)),
            nms_iou=cfg.nms_iou,
            embed_dim=cfg.embed_dim,
            vocabulary=vocabulary,
            text_encoder=text_encoder,
            use_onnx=bool(getattr(cfg, "yolo_use_onnx", False)),
            models_dir=str(getattr(cfg, "models_dir", "storage/models")),
        )
    if backend == "colab":
        return ColabDeticClient(
            colab_url=cfg.colab_url,
            c_min=cfg.c_min,
            nms_iou=cfg.nms_iou,
            embed_dim=cfg.embed_dim,
            jpeg_quality=int(getattr(cfg, "jpeg_quality", DEFAULT_JPEG_QUALITY)),
            use_multipart_upload=bool(getattr(cfg, "use_multipart_upload", True)),
            pool_size=max(2, int(getattr(cfg, "prefetch_workers", 2)) * 2),
        )
    if backend == "local":
        return LocalDeticEngine(
            model_path=os.environ.get("LOCAL_DETIC_WEIGHTS"),
            config_path=os.environ.get("LOCAL_DETIC_CONFIG"),
            c_min=cfg.c_min,
            nms_iou=cfg.nms_iou,
            embed_dim=cfg.embed_dim,
            num_threads=cfg.decoder_threads,
            onnx_provider=str(getattr(cfg, "local_onnx_provider", "auto")),
        )
    if backend == "mock":
        return OfflineMockDetector(embed_dim=cfg.embed_dim)
    raise ValueError(
        f"Unsupported detector backend: {cfg.backend!r}. Expected 'yolo', 'colab', 'local', or 'mock'."
    )
