import math
import re
from typing import Sequence

import numpy as np


def l2_normalize(vec: np.ndarray, embed_dim: int = 512) -> np.ndarray:
    """Return a 1D L2-normalized float32 vector of exact shape (embed_dim,)."""
    if (
        isinstance(vec, np.ndarray)
        and vec.dtype == np.float32
        and vec.ndim == 1
        and vec.size == embed_dim
    ):
        norm = float(np.linalg.norm(vec))
        if abs(norm - 1.0) <= 1e-5:
            return vec
        if norm > 0.0:
            return (vec / norm).astype(np.float32, copy=False)
        return vec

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


def safe_slug(text: str, lowercase: bool = True) -> str:
    """Normalize arbitrary text into a filesystem-safe identifier."""
    base = text.strip().lower() if lowercase else text.strip()
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", base).strip("_")
    return cleaned or "item"


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute intersection-over-union between two xyxy bounding boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def box_ios(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute intersection-over-smaller-area (containment ratio) between two xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 0.0 else 0.0


def box_center_similarity(
    box_a: Sequence[float],
    box_b: Sequence[float],
    dt: float = 0.0,
) -> float:
    """Normalized box-center proximity in [0, 1], relaxed as dt grows."""
    ax = 0.5 * (float(box_a[0]) + float(box_a[2]))
    ay = 0.5 * (float(box_a[1]) + float(box_a[3]))
    bx = 0.5 * (float(box_b[0]) + float(box_b[2]))
    by = 0.5 * (float(box_b[1]) + float(box_b[3]))
    dist = math.hypot(ax - bx, ay - by)
    da = math.hypot(max(1.0, float(box_a[2]) - float(box_a[0])), max(1.0, float(box_a[3]) - float(box_a[1])))
    db = math.hypot(max(1.0, float(box_b[2]) - float(box_b[0])), max(1.0, float(box_b[3]) - float(box_b[1])))
    scale = max(1.0, 0.5 * (da + db) * (1.0 + max(0.0, float(dt))))
    return float(max(0.0, 1.0 - dist / scale))
