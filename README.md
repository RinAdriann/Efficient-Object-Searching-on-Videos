# Efficient Video Object Search

End-to-end video object search combining self-adaptive shake-invariant keyframe extraction (Component A), **YOLO26** detection, local `open_clip` peak-crop embeddings, temporal interval consolidation, and adaptive Faiss vector indexing with two-stage reranking (Component B).

Supports two ready-to-use runtime profiles (ideal for maintaining a main GPU/Colab branch and a full-CPU fork):

| Profile | Where Detection Runs | Model Format | Best For |
| --- | --- | --- | --- |
| **`normal`** *(default)* | Local CUDA GPU if available, **or** optional Google Colab T4 API URL (`colab/yolo_server.py`) | PyTorch FP16/FP32 (`yolo26s.pt`) | Machines with NVIDIA GPU or free/Pro Colab T4 |
| **`cpu`** | 100% local CPU | Auto-exported cached ONNX Runtime (`storage/models/yolo26s.onnx`) | Laptops without GPU (e.g., AMD Ryzen 7 5800U) |

## Repository Layout

```text
ThesisProject/
├── app.py                  # Streamlit UI (profile switch, detected-object selector, Ch. 5 tab)
├── config.py               # PipelineConfig + from_profile("normal" | "cpu")
├── requirements.txt        # Dependencies (includes ultralytics, open-clip-torch, onnxruntime)
├── pipeline/               # Core 5-stage pipeline
│   ├── ingest.py           # Ring-buffer decoder + self-adaptive hybrid keyframe filter
│   ├── detector.py         # YOLO26 (PyTorch & auto-ONNX), Colab API client, Local ONNX, Mock
│   ├── temporal.py         # Temporal merging, optional track gating, CLIP crop blending, thumbs
│   ├── indexer.py          # Disk-backed memmap + adaptive Faiss (auto, SQ8, IVF-PQ, OPQ+IVF-PQ)
│   ├── retriever.py        # Local open_clip encoder + Stage 1/2 Faiss retriever
│   └── visualizer.py       # Corner-accented bounding box rendering
├── evaluation/             # Chapter 5 benchmarking & datasets
│   ├── registry.py         # Table 3.1 datasets (CAVIAR, UCF101, EPIC-KITCHENS) & 30 queries
│   ├── dataset_prep.py     # Corpus scanner & *_gt.json manifest CLI
│   ├── metrics.py          # FPS_effective, Skimming Ratio, R_drop, tIoU Precision/Recall/F1
│   └── run_benchmark.py    # Baselines, tau_motion sweep, and Table 3.3 4-way ablation CLI
├── colab/                  # Remote T4 GPU servers
│   ├── yolo_server.py      # FastAPI YOLO26 / YOLOE-26 server (FP16 + multipart JPEG)
│   ├── yolo_server.ipynb   # Colab T4 launcher notebook for YOLO26
│   ├── detic_server.py     # Legacy Detic ResNet-50 server (with default vocab fallback)
│   └── detic_server.ipynb  # Legacy Detic Colab launcher
└── tests/
    └── test_pipeline.py    # Unit and integration tests
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Using the Colab T4 GPU Server (`normal` profile)
1. Open `colab/yolo_server.ipynb` in Google Colab (T4 GPU runtime).
2. Upload `colab/yolo_server.py` and run all cells.
3. Paste the printed `DETIC_API_URL` into **Colab T4 API URL (optional)** in the Streamlit sidebar. Leave it blank to run locally.

### Using Full CPU ONNX (`cpu` profile)
Switch **Execution Mode** in the sidebar to **Full CPU (ONNX Optimized)** (or pass `--profile cpu` on the CLI). On first run it automatically exports `yolo26s.pt` to `storage/models/yolo26s.onnx` (gitignored) and reuses it on every subsequent run.

## CLI Benchmarks & Tests

```powershell
# Normal profile (local GPU/CPU PyTorch or Colab T4 URL)
.\.venv\Scripts\python.exe -m evaluation.run_benchmark --profile normal --video D:\Thesis\Dataset\high_caviar\30s\clip_01_30s.mp4 --auto-mad --ablation

# Full CPU profile (auto-ONNX Runtime)
.\.venv\Scripts\python.exe -m evaluation.run_benchmark --profile cpu --video D:\Thesis\Dataset\high_caviar\30s\clip_01_30s.mp4 --auto-mad --ablation

# Run unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Pushing / Forking to GitHub

Weights (`*.pt`, `*.onnx`), runtime caches (`storage/`, `outputs/`), raw videos, and `.venv/` are already excluded in `.gitignore`.

```powershell
git add .
git commit -m "Add normal (GPU/Colab T4) and full-CPU ONNX YOLO26 profiles"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
