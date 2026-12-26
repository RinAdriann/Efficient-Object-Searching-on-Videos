"""Standalone Colab T4 GPU FastAPI server for Ultralytics YOLO26 / YOLOE-26.

Endpoints (identical contract to ColabDeticClient):
  - GET  /health
  - POST /detect_batch_multipart  (raw binary JPEG uploads)
  - POST /detect_batch            (base64 JSON fallback)
  - POST /encode_text             (optional CLIP text embeddings)
"""

import argparse
import atexit
import base64
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

EMBED_DIM = 512
DEFAULT_C_MIN = 0.30
DEFAULT_NMS_IOU = 0.45
MAX_BATCH_FRAMES = 32
MAX_FRAME_BYTES = 5 * 1024 * 1024
CLOUDFLARE_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


class BatchDetectRequest(BaseModel):
    frames: List[str] = Field(default_factory=list)
    c_min: float = DEFAULT_C_MIN
    nms_iou: float = DEFAULT_NMS_IOU
    vocabulary: Optional[List[str]] = None


class EncodeTextRequest(BaseModel):
    texts: List[str] = Field(default_factory=list)


def _deterministic_embed(text: str, embed_dim: int = EMBED_DIM) -> List[float]:
    vec = np.zeros(embed_dim, dtype=np.float32)
    words = re.findall(r"[a-z0-9]+", text.strip().lower()) or [text.strip().lower()]
    for token in words:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for idx in range(0, len(digest), 4):
            bucket = int.from_bytes(digest[idx : idx + 2], "little") % embed_dim
            sign = 1.0 if (digest[idx + 2] % 2 == 0) else -1.0
            vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm).tolist() if norm > 0.0 else vec.tolist()


class YoloServerEngine:
    """Loads YOLO26 / YOLOE-26 once on Colab T4 GPU with FP16 batched inference."""

    def __init__(
        self,
        model_name: str = "yolo26s.pt",
        device: str = "cuda",
        imgsz: int = 640,
    ) -> None:
        import torch
        from ultralytics import YOLO

        self.model_name = str(model_name)
        if device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA unavailable; falling back to CPU.", flush=True)
            device = "cpu"
        self.device = device
        self.imgsz = int(imgsz)
        self.use_half = self.device == "cuda"
        self._model = YOLO(self.model_name)
        self._active_vocab: List[str] = []
        self._emb_cache: Dict[str, List[float]] = {}
        self._clip_model: Any = None
        self._clip_tok: Any = None
        self._infer_lock = threading.Lock()
        self._is_dynamic_yoloe = (
            Path(self.model_name).name.lower().startswith("yoloe-")
            and "-pf" not in Path(self.model_name).name.lower()
        )
        self._try_load_clip()

    def _try_load_clip(self) -> None:
        try:
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32",
                pretrained="openai",
                device=self.device,
                force_quick_gelu=True,
            )
            model.eval()
            self._clip_model = model
            self._clip_tok = open_clip.get_tokenizer("ViT-B-32")
        except Exception as exc:
            logger.warning("open_clip unavailable on server; falling back to hash embeddings: %s", exc)
            self._clip_model = None
            self._clip_tok = None

    def set_vocab(self, vocab: Sequence[str]) -> None:
        if not self._is_dynamic_yoloe or not hasattr(self._model, "set_classes"):
            return
        cleaned = [v.strip() for v in vocab if v.strip()]
        if not cleaned:
            return
        with self._infer_lock:
            if cleaned == self._active_vocab:
                return
            self._model.set_classes(cleaned)
            self._active_vocab = cleaned

    def encode_texts(self, texts: Sequence[str]) -> List[List[float]]:
        cleaned = [t.strip() for t in texts if t.strip()]
        if not cleaned:
            return []
        if self._clip_model is not None and self._clip_tok is not None:
            import torch

            prompted = [
                t
                if t.lower().startswith(("a photo of", "an image of"))
                else f"a photo of a {t}"
                for t in cleaned
            ]
            tokens = self._clip_tok(prompted).to(self.device)
            with torch.no_grad():
                feats = self._clip_model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            return feats.cpu().float().numpy().tolist()
        return [_deterministic_embed(t) for t in cleaned]

    def _get_label_emb(self, label: str) -> List[float]:
        cached = self._emb_cache.get(label)
        if cached is not None:
            return cached
        emb = self.encode_texts([label])[0]
        self._emb_cache[label] = emb
        return emb

    def predict_batch(
        self,
        images: List[np.ndarray],
        c_min: float,
        nms_iou: float,
        vocabulary: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if not images:
            return {"detections": [], "label_embeddings": {}, "nms_applied": True}
        with self._infer_lock:
            if vocabulary and self._is_dynamic_yoloe and hasattr(self._model, "set_classes"):
                cleaned = [v.strip() for v in vocabulary if v.strip()]
                if cleaned and cleaned != self._active_vocab:
                    self._model.set_classes(cleaned)
                    self._active_vocab = cleaned
            results = self._model.predict(
                source=images,
                conf=float(c_min),
                iou=float(nms_iou),
                imgsz=self.imgsz,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )
        batch_out: List[List[Dict[str, Any]]] = []
        label_embeddings: Dict[str, List[float]] = {}
        for res in results:
            names = getattr(res, "names", None) or getattr(self._model, "names", {})
            boxes = getattr(res, "boxes", None)
            dets: List[Dict[str, Any]] = []
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy()
                for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    cid = int(cls_id)
                    raw_name = names.get(cid, f"class_{cid}") if isinstance(names, dict) else names[cid]
                    label = str(raw_name).strip().lower()
                    if label not in label_embeddings:
                        label_embeddings[label] = self._get_label_emb(label)
                    dets.append(
                        {
                            "class_label": label,
                            "bbox": [int(round(float(v))) for v in xyxy[:4]],
                            "score": float(score),
                        }
                    )
            batch_out.append(dets)
        return {
            "detections": batch_out,
            "label_embeddings": label_embeddings,
            "nms_applied": True,
        }


def decode_jpeg_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image payload.")
    return img


def decode_b64_image(b64_str: str) -> np.ndarray:
    return decode_jpeg_bytes(base64.b64decode(b64_str))


def verify_token(
    expected: Optional[str],
    query_token: Optional[str],
    auth_header: Optional[str],
) -> None:
    if not expected:
        return
    bearer = (
        auth_header[7:].strip()
        if auth_header and auth_header.startswith("Bearer ")
        else None
    )
    expected_b = expected.encode("utf-8")
    q_ok = query_token is not None and hmac.compare_digest(query_token.encode("utf-8"), expected_b)
    b_ok = bearer is not None and hmac.compare_digest(bearer.encode("utf-8"), expected_b)
    if not (q_ok or b_ok):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


def _validate_inference_params(c_min: float, nms_iou: float, num_frames: int) -> None:
    if num_frames > MAX_BATCH_FRAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {num_frames} exceeds max {MAX_BATCH_FRAMES}.",
        )
    if not (0.0 <= float(c_min) <= 1.0):
        raise HTTPException(status_code=400, detail="c_min must be in [0.0, 1.0].")
    if not (0.0 < float(nms_iou) <= 1.0):
        raise HTTPException(status_code=400, detail="nms_iou must be in (0.0, 1.0].")


def create_app(engine: YoloServerEngine, api_token: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="Colab T4 YOLO26 Inference Server")

    @app.get("/health")
    def health(
        token: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        verify_token(api_token, token, authorization)
        return {
            "status": "ok",
            "model": engine.model_name,
            "device": engine.device,
            "embed_dim": EMBED_DIM,
        }

    @app.post("/detect_batch")
    def detect_batch(
        req: BatchDetectRequest,
        token: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        verify_token(api_token, token, authorization)
        if not req.frames:
            return {"detections": [], "label_embeddings": {}, "nms_applied": True}
        _validate_inference_params(req.c_min, req.nms_iou, len(req.frames))
        max_b64_len = (MAX_FRAME_BYTES * 4) // 3 + 4
        if any(len(b64) > max_b64_len for b64 in req.frames):
            raise HTTPException(
                status_code=413,
                detail=f"Frame payload exceeds {MAX_FRAME_BYTES} bytes limit.",
            )
        images = [decode_b64_image(b64) for b64 in req.frames]
        return engine.predict_batch(images, req.c_min, req.nms_iou, vocabulary=req.vocabulary)

    try:
        import multipart  # noqa: F401  # type: ignore[import-not-found]

        @app.post("/detect_batch_multipart")
        async def detect_batch_multipart(
            frames: List[UploadFile] = File(...),
            c_min: float = Form(default=DEFAULT_C_MIN),
            nms_iou: float = Form(default=DEFAULT_NMS_IOU),
            vocabulary: Optional[str] = Form(default=None),
            token: Optional[str] = Query(default=None),
            authorization: Optional[str] = Header(default=None),
        ) -> Dict[str, Any]:
            verify_token(api_token, token, authorization)
            if not frames:
                return {"detections": [], "label_embeddings": {}, "nms_applied": True}
            _validate_inference_params(float(c_min), float(nms_iou), len(frames))
            raw_blobs: List[bytes] = []
            for upload in frames:
                blob = await upload.read(MAX_FRAME_BYTES + 1)
                if len(blob) > MAX_FRAME_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded frame exceeds {MAX_FRAME_BYTES} bytes limit.",
                    )
                raw_blobs.append(blob)
            vocab_list = (
                [v.strip() for v in vocabulary.split(",") if v.strip()]
                if vocabulary
                else None
            )

            def _infer() -> Dict[str, Any]:
                images = [decode_jpeg_bytes(blob) for blob in raw_blobs]
                return engine.predict_batch(
                    images, float(c_min), float(nms_iou), vocabulary=vocab_list
                )

            return await run_in_threadpool(_infer)

    except ImportError:
        print("Note: python-multipart not installed; /detect_batch_multipart disabled.", flush=True)

    @app.post("/encode_text")
    def encode_text(
        req: EncodeTextRequest,
        token: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        verify_token(api_token, token, authorization)
        return {"embeddings": engine.encode_texts(req.texts)}

    return app


def start_cloudflare_tunnel(port: int, api_token: Optional[str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _cleanup() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    atexit.register(_cleanup)

    def _watch() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            match = CLOUDFLARE_URL_RE.search(line)
            if match:
                suffix = f"/?token={api_token}" if api_token else ""
                print(f"DETIC_API_URL={match.group(0)}{suffix}", flush=True)
                break

    threading.Thread(target=_watch, daemon=True).start()
    return proc


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Colab T4 GPU YOLO26 FastAPI server")
    parser.add_argument("--model", type=str, default="yolo26s.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--tunnel",
        type=str,
        default="cloudflare",
        choices=["cloudflare", "ngrok", "none"],
    )
    parser.add_argument("--token", type=str, default=os.environ.get("DETIC_API_TOKEN"))
    args = parser.parse_args()

    engine = YoloServerEngine(model_name=args.model, device=args.device, imgsz=args.imgsz)
    app = create_app(engine, api_token=args.token)
    if args.tunnel == "cloudflare":
        start_cloudflare_tunnel(args.port, args.token)
    elif args.tunnel == "ngrok":
        from pyngrok import ngrok

        if os.environ.get("NGROK_AUTHTOKEN"):
            ngrok.set_auth_token(os.environ["NGROK_AUTHTOKEN"])
        url = ngrok.connect(args.port, "http").public_url
        suffix = f"/?token={args.token}" if args.token else ""
        print(f"DETIC_API_URL={url}{suffix}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
