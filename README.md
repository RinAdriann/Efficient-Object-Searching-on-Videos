# Efficient Video Object Search

Object Sense searches objects inside video files without scanning every frame. It pairs self-adaptive keyframe extraction with **YOLO26** detection, local `open_clip` embeddings, temporal interval merging, and adaptive Faiss vector indexing with two-stage reranking.

Two runtime profiles share the same pipeline code and configuration:

| Profile | Where Detection Runs | Model Format | Best For |
| --- | --- | --- | --- |
| **`normal`** *(default)* | Local CUDA GPU if available, or optional Colab T4 API (`colab/yolo_server.py`) | PyTorch (`models/*.pt`) | Machines with a GPU or Colab T4 access |
| **`cpu`** | Local CPU via direct ONNX Runtime | ONNX (`models/*.onnx`, auto-exported if missing) | CPU-only laptops and offline runs |

On CPU-only systems, the app automatically picks `.onnx` over `.pt` when `yolo_auto_onnx_on_cpu` is enabled.

## System Pipeline

`pipeline/ingest.py` scores frames with one hybrid pass combining block-max MAD and luminance-aware HSV histogram distance. It caches reference stats, reuses a single `cv2.absdiff` call, and keeps a 2.5 s static keepalive so idle CCTV stays covered.

`pipeline/detector.py` runs `.onnx` models straight through `onnxruntime.InferenceSession` with `ORT_ENABLE_ALL`, one inter-op thread, and up to eight physical intra-op threads. No PyTorch wrapper sits in the CPU inference path. CPU mode also defaults to `batch_size = 1`, which kept activations in cache and beat larger batches in local tests.

Dynamic rectangular letterboxing (`yolo_rect = True`) clamps stride-aligned input sizes between `640` and `864` based on the clip resolution. Small clips (`384x288`, `320x240`) stay at `640`. Wider clips like `854x480` keep more real image pixels instead of padding to a square.

Detection uses dual-threshold hysteresis. YOLO26 reads candidates down to `yolo_conf_low = 0.15` so brief blur or occlusion does not break a track. Merged intervals only pass if their peak score reaches `yolo_conf = 0.35`. YOLO NMS uses `yolo_iou = 0.70`, separate from the legacy Detic `nms_iou = 0.45`.

`pipeline/temporal.py` merges detections with a uniform `tau_gap = 2.6` s, just above the 2.5 s keepalive. Each JPEG keyframe is decoded at most once across CLIP crop encoding and thumbnail export.

`pipeline/retriever.py` averages five prompt templates per query and subtracts the `"object"` baseline vector before L2 normalization. With `clip_visual_weight = 0.6` and `tau_sim = 0.35`, unrelated classes fall well below true matches.

`pipeline/indexer.py` writes JSON metadata and float32 `embeddings.mmap` files. Small corpora use `IndexFlatIP`, where Stage 1 scores are already exact inner products and skip the memmap read. Larger corpora step up to `IndexIVFSQ8` or `OPQ+IndexIVFPQ`.

The sidebar in `app.py` scans `models/` directly instead of using a hardcoded list. **Full CPU (ONNX Optimized)** shows `.onnx` files, and **Normal (GPU / Colab T4 API)** shows `.pt` files. Switching modes keeps the matching model stem (for example, `yolo26s.pt` to `yolo26s.onnx`).

Small-object ROI zoom and background tiling are off by default for speed. When turned on, guards (`roi_min_source_dim = 640`, `roi_min_crop_dim = 192`, `roi_merge_ios = 0.75`) stop tiny-crop hallucinations and border-clipped duplicates.

### Measured Impact (9 clips, 30 s, 92 ground-truth intervals, CPU ONNX)

| Metric | Previous Baseline | Current Pipeline |
| --- | ---: | ---: |
| Detection time (601 keyframes) | 55.7 s | 53.9 s |
| Pre-retrieval Precision / Recall / F1 | 0.299 / 0.315 / 0.307 | 0.391 / 0.391 / 0.391 |
| Post-retrieval F1 | 0.147 | 0.391 |
| Stored intervals | 97 | 92 |

## Repository Layout

```text
ThesisProject/
├── app.py                  # Two-screen Streamlit UI (upload, preview, sidebar profiles)
├── config.py               # PipelineConfig and from_profile("normal" | "cpu")
├── requirements.txt        # Python dependencies
├── models/                 # Local weights (e.g., yolo26s.pt, yolo26s.onnx; gitignored)
├── pipeline/               # Core 5-stage pipeline
│   ├── utils.py            # Shared L2 norm, slug, IoU, IoS, and center-similarity helpers
│   ├── ingest.py           # Threaded decoder and self-adaptive hybrid keyframe filter
│   ├── detector.py         # Direct ONNX YOLO26, PyTorch YOLO26, Colab client, local/mock
│   ├── temporal.py         # Temporal merging, hysteresis filter, CLIP crops, thumbnails
│   ├── indexer.py          # Disk-backed memmap and adaptive Faiss index builder
│   ├── retriever.py        # Local open_clip encoder and two-stage/linear retrievers
│   └── visualizer.py       # Box overlay rendering and H.264 preview export
├── evaluation/             # Chapter 5 benchmarking and dataset tools
│   ├── registry.py         # CAVIAR, UCF101, and EPIC-KITCHENS metadata + 30 queries
│   ├── dataset_prep.py     # Corpus scanner and *_gt.json manifest CLI
│   ├── metrics.py          # FPS_effective, Skimming Ratio, R_drop, tIoU metrics
│   └── run_benchmark.py    # Baselines, tau_motion sweep, and 4-way ablation CLI
├── colab/                  # Optional remote T4 GPU server
│   ├── yolo_server.py      # FastAPI YOLO26 / YOLOE-26 server
│   └── yolo_server.ipynb   # Colab T4 launcher notebook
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

Place your model weights inside `models/`. If you only have `yolo26s.pt` and switch to **Full CPU (ONNX Optimized)**, the first run exports and caches `models/yolo26s.onnx` for reuse.

### Using the Colab T4 GPU Server (`normal` profile)

1. Open `colab/yolo_server.ipynb` in Google Colab with a T4 GPU runtime.
2. Upload `colab/yolo_server.py` and run all cells.
3. Paste the printed `DETIC_API_URL` into **Colab T4 API URL (optional)** in the sidebar. Leave it blank to run locally.

### Using Full CPU ONNX (`cpu` profile)

Select **Full CPU (ONNX Optimized)** in the sidebar, or pass `--profile cpu` on the CLI. The dropdown lists every `.onnx` file found in `models/`.

## CLI Benchmarks and Tests

```powershell
# Normal profile (local GPU/CPU PyTorch or Colab T4 URL)
.\.venv\Scripts\python.exe -m evaluation.run_benchmark --profile normal --video D:\Thesis\Dataset\high_caviar\30s\clip_01_30s.mp4 --auto-mad --ablation

# Full CPU profile (direct ONNX Runtime)
.\.venv\Scripts\python.exe -m evaluation.run_benchmark --profile cpu --video D:\Thesis\Dataset\high_caviar\30s\clip_01_30s.mp4 --auto-mad --ablation

# Run unit and integration tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Pushing or Forking to GitHub

Weights (`*.pt`, `*.onnx`), runtime caches (`storage/`, `outputs/`), raw videos, and `.venv/` are excluded in `.gitignore`.

```powershell
git add .
git commit -m "Update pipeline optimizations and README"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
