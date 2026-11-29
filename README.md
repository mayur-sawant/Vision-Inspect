# VisionInspect

**AI-powered industrial visual quality inspection.** Upload a product image, and an
[EfficientAD](https://arxiv.org/abs/2303.14535) anomaly detector (trained with
[Anomalib](https://anomalib.readthedocs.io/en/stable/), served with ONNX Runtime) returns a calibrated
normal/anomalous decision, an anomaly score, a pixel heatmap, highlighted regions, a visual-extent
estimate and a downloadable PDF report.

> **Project status.** Implemented, trained and tested end to end. An EfficientAD-S model was trained on
> VisA capsules (4,610 steps, 10 epochs, NVIDIA MX250, 2 h 16 min), calibrated, exported to a verified
> ONNX file and evaluated on the held-out test split: **image AUROC 0.690, pixel AUROC 0.924, AUPRO 0.603,
> precision 0.957 / recall 0.220** at the calibrated threshold. See [Results](#results). Not yet done:
> cloud deployment and Hugging Face publishing (they need the owner's accounts), and Docker was not
> available on the development machine. The model binaries are not committed (`.gitignore`); retrain
> with [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) or publish them to the Hub.

## Results

EfficientAD-S, 256×256, trained 4,610 steps (10 epochs) on 461 normal capsules images. Thresholds were
calibrated on 81 normal validation images. Evaluated with the exported ONNX model on the **held-out
official VisA test split** (60 normal + 100 anomalous):

| Metric | Value |
|---|---|
| Image AUROC | **0.690** |
| Pixel AUROC | **0.924** |
| AUPRO (FPR ≤ 0.3) | 0.603 |
| Precision / Recall / F1 @ calibrated threshold | 0.957 / 0.220 / 0.358 |
| Confusion matrix (positive = anomalous) | TP 22 · FP 1 · TN 59 · FN 78 |
| Pixel F1 / IoU @ pixel threshold | 0.273 / 0.158 |

How to read it:

* **Localisation is good** (pixel AUROC 0.92). When the model flags something, it points at the right place.
* **Precision is very high, recall low.** The threshold is the 99th percentile of normal scores, so the
  system rarely raises false alarms (1 of 60 normal test images) but misses many defects.
* **Misses are mostly tiny defects.** Each 1500×1000 photo is shrunk to 256×256, so a small spot covers
  only a few pixels. Large defects (deformed or broken capsules) are caught with scores several times
  the threshold.
* This run is **4,610 steps**; the paper trains for 70,000. Higher resolution or tiling, longer training,
  and a labelled validation set for cost-aware thresholds are the obvious next improvements.

---

## 1. Project overview

VisionInspect is an end-to-end computer-vision application:

* **Training stack** (PyTorch + Anomalib): VisA dataset adapter, EfficientAD training on normal images,
  threshold calibration on held-out normal images, evaluation on the official test split, ONNX export
  with numerical verification.
* **Serving stack** (FastAPI + ONNX Runtime, no torch): validated uploads, real inference, anomaly maps,
  heatmaps/overlays, connected-component regions, PDF reports, bounded in-memory history.
* **Dashboard** (React + Vite): drag-and-drop inspection, before/after comparison slider, region boxes,
  session history, model-performance page, report downloads.

## 2. Problem statement

Manual visual inspection is slow and inconsistent, while supervised defect classifiers need many labelled
examples of every defect type, which are rare and expensive to collect. Defects are also open-ended: a new
kind of flaw can appear at any time.

## 3. Objectives

* Detect *deviations from normal appearance* using only defect-free training images.
* Localise suspicious regions at pixel level and explain the decision visually.
* Use thresholds calibrated on validation data, never on the test set, and report honest metrics.
* Deploy cheaply: CPU-only inference, scale-to-zero hosting, artifacts on the Hugging Face Hub.

## 4. Technologies

| Layer | Technologies |
|---|---|
| Model / training | Python 3.12, PyTorch, Anomalib 2.7 (EfficientAD), Lightning, ONNX |
| Vision / processing | OpenCV, Pillow, NumPy |
| Serving | FastAPI, Pydantic v2, pydantic-settings, ONNX Runtime, ReportLab, huggingface_hub |
| Frontend | React 19, React Router 7, Vite 8, plain CSS, Fetch API, IndexedDB/localStorage |
| Testing | pytest, FastAPI TestClient, Vitest, Testing Library |
| Delivery | Docker, docker-compose, GitHub Actions, Google Cloud Run, Vercel, Hugging Face Hub |

## 5. Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (Vercel)"]
        UI["React dashboard"] --> IDB[("IndexedDB / localStorage<br/>session history")]
    end
    subgraph Run["Google Cloud Run (FastAPI, CPU)"]
        API["REST API /api/v1"] --> SVC["InspectionService"]
        SVC --> PRE["preprocessing.py<br/>validate, EXIF, RGB, resize"]
        SVC --> ENG["InferenceEngine<br/>ONNX Runtime singleton"]
        SVC --> POST["anomaly_map.py + visualization.py<br/>heatmap, overlay, regions, extent"]
        SVC --> STORE[("Bounded LRU<br/>result cache")]
        API --> PDF["report_generator.py<br/>ReportLab PDF"]
    end
    HF[("Hugging Face Hub<br/>model.onnx + calibration")] -- "download once at startup<br/>(pinned revision)" --> ENG
    UI -- "multipart upload (FormData)" --> API
    API -- "JSON + data-URL images" --> UI

    subgraph Offline["Offline training (PyTorch + Anomalib)"]
        DS[("VisA capsules")] --> TR["train.py"] --> CAL["calibrate.py"] --> EXP["export_model.py"] --> EV["evaluate.py"]
    end
    EXP -- "scripts/publish_model.py" --> HF
```

The **same** `backend/app/services/preprocessing.py` is imported by the training dataset adapter and the
API, so training and production preprocessing are identical by construction (and tested to be identical).

## 6. Folder structure

```
VisionInspect/
├── backend/
│   ├── app/                         # production API (no torch dependency)
│   │   ├── main.py                  # app factory, lifespan (load model once), CORS, error handlers
│   │   ├── core/                    # config.py (pydantic-settings), logging.py, exceptions.py
│   │   ├── api/                     # router.py, deps.py, routes/{health,inspection,categories,metrics}.py
│   │   ├── schemas/inspection.py    # Pydantic response models
│   │   ├── services/
│   │   │   ├── preprocessing.py     # validation + shared preprocessing contract
│   │   │   ├── inference.py         # ONNX Runtime engine, artifact/calibration validation
│   │   │   ├── anomaly_map.py       # display scaling, connected components, extent
│   │   │   ├── visualization.py     # heatmap, overlay, boxes, encoding
│   │   │   ├── inspection_service.py# orchestration
│   │   │   ├── report_generator.py  # PDF
│   │   │   └── artifacts.py         # Hugging Face Hub download
│   │   └── repositories/result_store.py  # bounded thread-safe LRU cache
│   ├── training/
│   │   ├── visa.py                  # VisA metadata, official split parsing, manifest + validation
│   │   ├── dataset.py               # reusable dataset adapter, mask loader, Lightning DataModule
│   │   ├── train.py / calibrate.py / export_model.py / evaluate.py
│   │   ├── metrics.py               # AUROC, AUPRO, P/R/F1, calibration math (NumPy)
│   │   └── common.py                # paths, model loading, torch/ONNX scorers
│   ├── tests/                       # pytest suite (+ synthetic fixtures, tiny test ONNX graph)
│   ├── requirements.txt             # serving deps (Docker image)
│   ├── requirements-train.txt       # + torch, anomalib, onnx (training only)
│   ├── requirements-dev.txt         # pytest, httpx, onnx
│   └── Dockerfile
├── frontend/
│   ├── src/{components,pages,services,hooks,utils,test}/ App.jsx main.jsx styles.css
│   ├── public/  index.html  vite.config.js  vercel.json  Dockerfile  nginx.conf
├── scripts/
│   ├── download_dataset.py          # VisA download (streamed, category subset)
│   ├── download_imagenette.py       # penalty images for EfficientAD
│   ├── prepare_dataset.py / validate_dataset.py
│   └── publish_model.py             # Hugging Face Hub upload (dry run by default)
├── datasets/{raw,processed}/        # not committed
├── artifacts/{model,calibration,evaluation}/   # binaries not committed
├── docs/                        # HOW_TO_RUN, TRAINING_GUIDE, PROJECT_EXPLAINED, CODE_GUIDE,
│                                #   DEPLOYMENT, PROJECT_STATUS
├── .github/workflows/{ci.yml,deploy-backend.yml}
├── docker-compose.yml  cloudbuild.yaml  .env.example  .gitignore
```

## 7. Dataset: VisA

[Visual Anomaly (VisA)](https://registry.opendata.aws/visa/) by Amazon: 10,821 high-resolution images
(9,621 normal, 1,200 anomalous) of 12 objects, with image- and pixel-level annotations. The project starts
with **capsules** only. The official one-class split (`split_csv/1cls.csv` from
[amazon-research/spot-diff](https://github.com/amazon-research/spot-diff)) was inspected and is used as is:

| Split | Source | Capsules images | Used for |
|---|---|---|---|
| `train` | official train minus holdout | 461 normal | EfficientAD training |
| `val` | **our** seeded 15 % holdout of official train (seed 42) | 81 normal | EfficientAD map-normalisation quantiles, threshold calibration |
| `test` | official test, untouched | 60 normal + 100 anomalous (with masks) | final evaluation only |

Validation is normal-only by construction: anomalous images never enter training or calibration, and the
test set is never used for tuning. `scripts/validate_dataset.py` checks this (no anomalies in train/val, no
overlap between splits, every anomaly has a readable, non-empty mask of matching size).

Adding a category: `download_dataset.py --category pcb1` → `prepare_dataset.py --category pcb1` →
train/calibrate/export/evaluate with `--category pcb1`. The API discovers every complete
`artifacts/model/<category>/` bundle at startup.

## 8. Dataset license and attribution

VisA is released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

> Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer.
> *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation.* ECCV 2022.
> Dataset: https://registry.opendata.aws/visa/ · Code: https://github.com/amazon-research/spot-diff

Dataset images are not committed to this repository and not uploaded with model artifacts.
EfficientAD's penalty loss uses [Imagenette](https://github.com/fastai/imagenette) (fast.ai, Apache-2.0).
The pretrained EfficientAD teacher weights are downloaded by Anomalib from its official release.

## 9. Anomaly detection, not defect classification

The model never sees a defect during training. It learns the appearance of **normal** capsules, and at
inference time measures how far each image region deviates from it. Consequences:

* Output = *anomalous or normal* plus *where*, not *which defect*. VisionInspect never labels a region as
  "crack" or "scratch". That would need a separately validated classifier.
* The raw anomaly score is **not a probability**. Decisions use a threshold calibrated on normal
  validation data, and the UI shows the score as a multiple of that threshold (1.00× = boundary).

## 10. EfficientAD architecture

EfficientAD (Batzner, Heckler, König, WACV 2024) has three lightweight networks:

1. **Teacher**: a patch description network (PDN, 4 conv layers) distilled from a pretrained backbone.
   It is frozen, and its features are standardised with channel mean/std computed on the training images.
2. **Student**: a PDN with twice the output channels, trained to mimic the teacher on normal images (hard
   feature loss) while being penalised for mimicking it on ImageNet-like images (Imagenette). At test time,
   student-teacher discrepancy marks *structural* (local) anomalies.
3. **Autoencoder**: reconstructs teacher features through a bottleneck; the second half of the student
   predicts the autoencoder output. Their discrepancy catches *logical* (global) anomalies.

The two maps are normalised with quantiles (q90, q99.5) of normal validation maps and averaged. The image
score is the map maximum. EfficientAD-S has 8.1 M parameters (32 MB float32 ONNX), and anomalib applies
ImageNet normalisation inside the network, so inputs are simply RGB in [0, 1].

## 11. Training workflow

```mermaid
flowchart TD
    A["download_dataset.py<br/>stream-extract capsules"] --> B["prepare_dataset.py<br/>manifest: train / val / test"]
    B --> C["validate_dataset.py<br/>split hygiene + masks"]
    C --> D["train.py<br/>EfficientAD on NORMAL train images<br/>+ map quantiles on normal val"]
    D --> E["calibrate.py<br/>thresholds from normal val only"]
    E --> F["export_model.py<br/>ONNX + verification vs PyTorch"]
    F --> G["evaluate.py<br/>held-out test: AUROC, AUPRO, P/R/F1"]
    G --> H["publish_model.py<br/>Hugging Face Hub (pinned revision)"]
```

`train.py` uses anomalib's `EfficientAd` Lightning module with a Lightning `Trainer` and our
`VisaDataModule`. Anomalib's own pre/post-processors are disabled because our shared preprocessing
already produced the tensors. It saves `efficientad_weights.pt` (weights plus normalisation buffers),
`model_config.json` (architecture, preprocessing contract, model version), `training_metadata.json`
(counts, hyper-parameters, timing, environment), CSV loss logs, a Lightning checkpoint and `train.log`.

Defaults suit a small machine: 256×256 input, batch size 1 (required by EfficientAD), automatic device
selection with CPU fallback, configurable epochs/steps, and `num_workers=0` (Windows-friendly).

## 12. Evaluation methodology

`evaluate.py` scores the **official held-out test split** with the exported ONNX model, the artifact
that is actually deployed (`--backend torch` evaluates the PyTorch weights instead).

* Threshold-free: **image AUROC**, **pixel AUROC** (ground-truth masks resized to 256×256, nearest),
  **AUPRO** up to FPR 0.3 (per-region overlap, the MVTec AD localisation metric).
* At the calibrated thresholds: **precision, recall, F1**, accuracy, specificity, **confusion matrix**,
  and pixel-level precision/recall/F1/IoU.
* For reference only: the oracle best F1 on test, clearly labelled and never used for deployment.
* Outputs: `evaluation.json`, `evaluation_report.md`, and example panels (`examples/*.png`: original |
  heatmap | overlay with ground truth in green and prediction in red).

Metrics are implemented from first principles in `backend/training/metrics.py` (AUROC via Mann-Whitney U
with tie handling) and unit-tested against brute-force definitions.

**Calibration** (`calibrate.py`, method `normal_validation_quantile`): image threshold = 99th percentile
of normal-validation image scores (≈1 % expected false alarms on normal parts); pixel threshold = 99.9th
percentile of normal-validation map pixels; heatmap colour range centred on the pixel threshold. The
calibration file stores the thresholds, the normal score distribution, the method, the model version,
the category and the preprocessing contract. The API refuses to load a calibration whose model version or
preprocessing does not match the model.

## 13. Image preprocessing

`backend/app/services/preprocessing.py`:

1. **Size check** on raw bytes (`MAX_UPLOAD_SIZE_MB`), also enforced while streaming the upload and by a
   `Content-Length` middleware.
2. **Format sniffing from magic bytes.** JPEG, PNG and WebP only. Filename and `Content-Type` are ignored.
3. **Header-only dimension check** before decoding (min/max side, `MAX_IMAGE_PIXELS`), with Pillow's
   decompression-bomb warning promoted to an error.
4. `verify()` + full decode. Corrupt or truncated files are rejected with HTTP 422.
5. **EXIF orientation** applied (`ImageOps.exif_transpose`), then conversion to RGB (alpha composited).
6. `cv2.resize(..., INTER_AREA)` to 256×256, scaled to float32 [0, 1], NCHW.

Uploads are processed in memory and never written to disk by the application.

## 14. Inference workflow

```mermaid
sequenceDiagram
    participant U as React UI
    participant A as FastAPI
    participant P as preprocessing
    participant M as EfficientAD (ONNX Runtime)
    participant V as post-processing
    U->>A: POST /api/v1/inspections (image, category)
    A->>A: category ready? upload <= limit?
    A->>P: decode_image_bytes (magic bytes, bomb guard, EXIF, RGB)
    P->>M: 1x3x256x256 float32
    M-->>A: anomaly_map 256x256, pred_score
    A->>A: score > calibrated threshold?
    A->>V: resize map, fixed-range colour scale, regions, extent
    V-->>A: heatmap / overlay JPEGs, regions
    A->>A: store in bounded LRU cache
    A-->>U: 201 JSON (+ data-URL images)
    U->>U: save to IndexedDB, render result
```

The ONNX model is loaded **once per process** in the FastAPI lifespan and validated against its config
and calibration. If artifacts are missing or inconsistent, the category is reported as not ready and
`POST /inspections` returns **503 `model_not_ready`**. There is no fallback "normal" prediction.

## 15. Heatmap generation

* The raw 256×256 map is resized bilinearly to the display image (longest side ≤ 1024 px).
* It is scaled to colours with a **fixed range from calibration** `[median normal pixel, 2·t_pix − median]`,
  not per-image min-max, so a normal image stays cool instead of being stretched to red. The colour
  midpoint equals the pixel threshold.
* TURBO colour map. The overlay blends the heatmap with per-pixel weight `alpha·(0.25 + 0.75·intensity)`,
  so normal areas keep their appearance (`OVERLAY_ALPHA`).
* Regions: threshold at the calibrated pixel threshold, 3×3 morphological opening, 8-connected components,
  minimum area max(16 px, 0.02 % of image). Each region reports its bounding box (original pixels and
  normalised), area, area %, and mean/max score.
* **Visual anomaly extent** (`low`/`medium`/`high`, `none` if normal): `high` if score ≥ 2.0× threshold
  or affected area ≥ 5 %; `medium` if ≥ 1.4× or ≥ 1 %; otherwise `low`. This is a documented heuristic,
  **not an engineering damage assessment**.

## 16. REST API

Interactive docs: `http://localhost:8000/docs` (Swagger UI) and `/openapi.json`.

| Method | Path | Description |
|---|---|---|
| GET | `/` | API name and version |
| GET | `/health` | Status, model readiness, ready categories, artifact source |
| GET | `/api/v1/categories` | Categories with `ready` flag and model version |
| POST | `/api/v1/inspections` | Multipart `image` + `category` (`?include_images=false` to omit data URLs) → **201** |
| GET | `/api/v1/inspections/{id}` | Recent result (from the in-memory cache) |
| GET | `/api/v1/inspections/{id}/visualization?kind=original\|heatmap\|overlay` | JPEG |
| GET | `/api/v1/inspections/{id}/report` | PDF download |
| GET | `/api/v1/metrics?category=capsules` | Metrics from `evaluation.json`, or `not_evaluated` |

Errors are JSON `{"error": code, "message": ..., "details": {...}}`: 404 `unsupported_category` /
`inspection_not_found`, 413 `payload_too_large`, 415 `unsupported_media_type`, 422 `invalid_image` /
`validation_error`, 500 `inference_failed` / `internal_error`, 503 `model_not_ready` /
`invalid_model_configuration`.

**Persistence model:** results live in a bounded in-memory LRU (`INSPECTION_CACHE_SIZE`). On Cloud Run
they are lost when the instance restarts or scales to zero. Visualizations are therefore returned in the
initial response, and the browser keeps its own history in IndexedDB.

## 17. React frontend

* **Dashboard**: session KPIs (total/normal/anomalous, average processing time), outcome donut, recent
  activity, live model status (polls `/health`), category readiness.
* **New Inspection**: drag-and-drop or file picker, client-side pre-validation, preview with scanning
  animation, category selector (untrained categories are disabled), cancel, clear error messages, and a
  cold-start hint.
* **Inspection Result**: verdict banner, score gauge relative to the threshold, extent, processing time
  breakdown, Overlay/Heatmap/Original views, a **before/after compare slider**, toggleable SVG region
  boxes linked to the region table on hover, a factual explanation, and the PDF download.
* **History**: browser-only records (localStorage metadata + IndexedDB results) with filter and search.
* **Model Performance**: real metrics from `/api/v1/metrics` (AUROC, precision/recall/F1, AUPRO,
  confusion matrix, test score distribution against the threshold). If no evaluation exists it shows an
  honest "Not yet evaluated" state.
* **Reports**: per-inspection PDF downloads, with a clear message when the server cache has expired.

All HTTP calls go through `src/services/api.js` (`VITE_API_BASE_URL`, FormData uploads, timeouts, typed
errors).

## 18. Installation

Requirements: Python 3.12 (64-bit), Node.js 20.19+ (tested with 26), Git. About 5 GB of free disk for the
training environment plus dataset.

```bash
python -m venv .venv
.venv\Scripts\activate                    # Windows  (Linux/macOS: source .venv/bin/activate)

pip install -r backend/requirements.txt -r backend/requirements-dev.txt   # API + tests
pip install -r backend/requirements-train.txt                             # + training stack (torch, anomalib)
```

GPU (optional): the default PyPI torch wheel on Windows is CPU-only. For an NVIDIA GPU, install a CUDA
build that matches your GPU *before* the training requirements, for example
`pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126`
(the cu126 line is the one Anomalib 2.7 lists for older GPUs, and it supports Pascal `sm_61`: verified on
an MX250). Then check with
`python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"`.

## 19. Dataset download

```bash
python scripts/download_dataset.py --category capsules          # asks for confirmation
python scripts/download_imagenette.py                           # ~340 MB, EfficientAD penalty images
python scripts/prepare_dataset.py --category capsules
python scripts/validate_dataset.py --category capsules
```

Storage: VisA is a single **~1.9 GB** archive (all categories; no per-category download exists). The
script **streams** it and extracts only the requested categories (capsules ≈ 165 MB on disk), so the
archive is never stored unless you pass `--keep-archive` (+1.9 GB). `--from-archive <tar>` extracts from a
previous download. Imagenette 320 px needs ~340 MB.

## 20. Model training

```bash
python -m backend.training.train --category capsules                       # 10 epochs (= 4,610 steps)
python -m backend.training.train --category capsules --max-steps 2000      # shorter budget
python -m backend.training.train --category capsules --device cuda         # force GPU
```

Options: `--epochs`, `--max-steps`, `--image-size` (multiple of 64), `--model-size small|medium`,
`--lr`, `--weight-decay`, `--device auto|cpu|cuda`, `--threads`, `--seed`, `--eval-batch-size`.

**Measured speed** on the development laptop at 256×256: about **7.5 s per training step** on the CPU
(Intel i5-8265U), and about **1.0 s per step on the NVIDIA MX250 GPU** with cuDNN autotuning
(`--cudnn-benchmark`, on by default for GPUs; without it the MX250 needed 4–6 s). The full 10-epoch run
(4,610 steps) took **135.5 minutes** on the MX250, including setup and laptop throttling (PyTorch
2.14.1+cu126, ~1.2 GB GPU memory). The paper trains for 70,000 steps; fewer steps train faster but
usually give lower accuracy. Step-by-step instructions: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

## 21. Threshold calibration and model evaluation

```bash
python -m backend.training.calibrate --category capsules      # normal validation images only
python -m backend.training.export_model --category capsules   # see section 22
python -m backend.training.evaluate --category capsules       # held-out test split, ONNX model
```

Order: **train → calibrate → export → evaluate.** Evaluation runs after calibration because precision,
recall and F1 are computed at the calibrated threshold, and after export so the deployed ONNX artifact
is the one measured. Threshold-free metrics are computed regardless.

## 22. Model export

`export_model.py` wraps the anomalib torch model, exports ONNX (opset 17; TorchScript exporter with
automatic fallback to the dynamo exporter), runs `onnx.checker`, and verifies the result against PyTorch
on real validation and test images: output names and shapes, anomaly-map max/mean absolute difference
(tolerance 1e-3), score relative difference (tolerance 1e-3), agreement of the calibrated decision, and
CPU latency. ONNX Runtime peak memory is measured in a fresh subprocess. Everything is written to
`export_report.json`. **If verification fails, the file is renamed `model.onnx.unverified` and the API
will not load it.**

### Measured performance (EfficientAD-S, 256×256, Intel i5-8265U CPU)

Measured with the trained model (export report and live API test) and during development.

| Measurement | Value |
|---|---|
| ONNX file size | 30.8 MB (8.1 M parameters) |
| ONNX vs PyTorch, anomaly map | max abs diff 5.8e-7 (tolerance 1e-3) |
| ONNX vs PyTorch, score | max rel diff 2.4e-6, 100 % decision agreement (16 real images) |
| CPU inference, ONNX Runtime | ~0.7–1.0 s per image (PyTorch in the same process: ~10–25 % slower) |
| ONNX Runtime peak memory (clean process) | ~291 MB |
| Full API process (uvicorn) after 11 inspections | ~362 MB RSS, ~406 MB peak (Windows) |
| End-to-end inspection, 1500×1000 VisA JPEG | ~0.9–1.3 s server-side (inference ~0.7–1.0 s, rendering ~0.14 s) |
| Response size with embedded visualizations | ~550 KB (`?include_images=false`: a few KB) |
| Training step, CPU | ~7.5 s |
| Training step, GPU (MX250) | ~1.0 s with `cudnn.benchmark` (~1.2 GB GPU memory); ~4.0–6.4 s without it |
| Full training run (4,610 steps, GPU) | 135.5 min, including setup and laptop throttling |

## 23. Run the application locally

```bash
# backend (from the repository root)
uvicorn backend.app.main:app --reload            # http://localhost:8000/docs

# frontend
cd frontend
npm install
npm run dev                                      # http://localhost:5173
npm run build                                    # production build -> frontend/dist
```

Copy `.env.example` to `.env` (backend) and set `VITE_API_BASE_URL` in `frontend/.env.local` if the API
is not on `http://localhost:8000`.

## 24. Docker

```bash
docker build -f backend/Dockerfile -t visioninspect-api .     # context = repo root
docker run -p 8000:8080 -v %cd%/artifacts:/app/artifacts -e MODEL_LOCAL_PATH=/app/artifacts visioninspect-api
docker compose up --build                                      # backend :8000 + frontend :5173
```

The image is `python:3.12-slim` with serving dependencies only (no torch/anomalib), runs as non-root
uid 10001, binds `0.0.0.0:$PORT` (default 8080), and has a `HEALTHCHECK` on `/health`. It contains no
dataset and no model: artifacts are mounted, or downloaded from the Hugging Face Hub at startup.

## 25. Free deployment

Step-by-step instructions, the environment variable reference and the **cost-awareness** section are in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). In short:

1. `python scripts/publish_model.py --repo-id <user>/visioninspect-efficientad --yes` (needs `HF_TOKEN`), then pin the printed commit as `MODEL_REVISION`.
2. `gcloud builds submit --config cloudbuild.yaml --substitutions=_IMAGE=...` and
   `gcloud run deploy ... --min-instances 0 --max-instances 2 --cpu-throttling --memory 1Gi` with
   `MODEL_REPO_ID`, `MODEL_REVISION` and `ALLOWED_ORIGINS`.
3. Vercel: Root Directory `frontend`, `VITE_API_BASE_URL=https://<cloud-run-url>`.
4. Add the Vercel origin to `ALLOWED_ORIGINS`, then verify `/health` reports `model_ready: true`.

Nothing has been deployed from this repository yet. The deployment requires your own accounts and
credentials.

## 26. Environment variables

See `.env.example` and the full table in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#6-environment-variable-reference).
Main ones: `APP_ENV`, `LOG_LEVEL`, `MODEL_REPO_ID`, `MODEL_REVISION`, `MODEL_LOCAL_PATH`, `MODEL_DEVICE`,
`MAX_UPLOAD_SIZE_MB`, `ALLOWED_ORIGINS`, `INSPECTION_CACHE_SIZE`, `HF_TOKEN` (private repos only) and
`VITE_API_BASE_URL` (frontend).

## 27. Example request and response

```bash
curl -X POST http://localhost:8000/api/v1/inspections?include_images=false \
  -F "image=@capsule.jpg" -F "category=capsules"
```

Real response from the trained model for a held-out defective test image
(`capsules/Data/Images/Anomaly/064.JPG`, a deformed capsule), numbers rounded and the second region
shortened:

```json
{
  "inspection_id": "8c031c58cd25401e939d66b1d5e378d2",
  "created_at": "2026-11-21T21:48:01.585849Z",
  "category": "capsules",
  "prediction": "anomalous",
  "is_anomalous": true,
  "anomaly_score": 1.0784,
  "score_ratio": 3.96,
  "decision": {"threshold": 0.2721, "pixel_threshold": 0.1173,
               "method": "normal_validation_quantile", "rule": "anomalous if anomaly_score > threshold"},
  "anomaly_extent": {"level": "high", "affected_area_pct": 2.86, "region_count": 2,
                     "rationale": "Score is 3.96x the calibrated threshold and 2.86% of the image exceeds the pixel threshold.",
                     "note": "Visual anomaly extent is a heuristic estimate ... not a verified engineering assessment of product damage."},
  "regions": [{"id": 1, "bbox": {"x": 277, "y": 145, "width": 270, "height": 259},
               "bbox_normalized": {"x": 0.185, "y": 0.145, "width": 0.180, "height": 0.259},
               "area_px": 42474, "area_pct": 2.83, "mean_score": 0.345, "max_score": 1.077},
              {"id": 2, "...": "small region near the image edge"}],
  "processing_time": {"total_ms": 1258.9, "decode_ms": 11.5, "preprocess_ms": 13.0,
                      "inference_ms": 1089.4, "postprocess_ms": 144.8},
  "image": {"width": 1500, "height": 1000, "format": "JPEG", "exif_transposed": false},
  "model": {"name": "EfficientAD-S", "version": "efficientad-s-capsules-202611212139", "category": "capsules",
            "runtime": "onnxruntime", "input_size": [256, 256], "calibration_method": "normal_validation_quantile"},
  "explanation": "The anomaly score is 1.0784 against a calibrated threshold of 0.2721 (3.96x the threshold). The image deviates from the learned normal appearance and is flagged as anomalous. 2 region(s) covering 2.86% of the image exceed the pixel threshold. The strongest region (R1) spans 270x259px at (277, 145). This indicates a visual deviation only; the model does not identify the specific defect type (e.g. crack or scratch).",
  "links": {"original": "/api/v1/inspections/8c03.../visualization?kind=original", "heatmap": "...",
            "overlay": "...", "report": "/api/v1/inspections/8c03.../report"},
  "visualizations": null
}
```

## 28. Testing

```bash
pytest backend/tests -v          # backend: no dataset or trained model needed
cd frontend && npm test          # Vitest + Testing Library
cd frontend && npm run build     # build validation
```

* Backend: preprocessing (JPEG/PNG/WebP, corrupt/truncated/empty files, oversize bytes and pixels, EXIF
  rotation, RGBA, train/serve parity), visualization (heatmap, overlay, connected components, bounding
  boxes, extent levels), inference (model loading through real ONNX Runtime with a tiny test graph,
  missing model, invalid configuration, version mismatch, unsupported category, inference failure,
  non-finite outputs, calibration), API (health, categories, uploads, spoofed content types, 404/413/415/
  422/503 paths, retrieval, visualizations, PDF report, cache eviction, CORS, metrics), schemas/settings,
  and metrics against brute-force definitions.
* `test_integration_real_trained_model` runs automatically when `artifacts/model/capsules/model.onnx`
  exists. It uses the real exported EfficientAD model (and real VisA test images if prepared).
* Frontend: upload validation, API service (FormData, error mapping, network failures), result rendering,
  category gating, and the upload flow.
* Mocked inference is used only to test code paths. It is never evidence of accuracy.

## 29. Limitations

* **Low image-level recall** (0.22 at the calibrated threshold): small defects are lost at 256×256 and
  the threshold favours few false alarms. Model binaries are not committed to the repository; they are
  regenerated by training or published to the Hugging Face Hub.
* One category (capsules) is configured initially, and models are category-specific.
* The score is not a probability, and the threshold assumes imaging conditions similar to VisA. Other
  cameras, lighting or product variants need re-calibration (and usually re-training).
* No defect-type classification. Visual extent is a heuristic, not a damage assessment.
* The Cloud Run free-tier design keeps history in memory only (lost on restart). Browser history is
  per-device.
* CPU training is slow (about 7.5 s/step on a 4-core laptop CPU); a GPU is strongly recommended.

## 30. Future improvements

* Higher input resolution (e.g. 512) or tiled inference to catch small defects, and longer training
  (the paper uses 70,000 steps).
* Train and calibrate all 12 VisA categories; per-category model cards.
* Validation with real anomalies (for example, a small labelled validation subset) for F1-optimal or
  cost-sensitive thresholds, with uncertainty bands.
* INT8 quantisation (ONNX Runtime) for faster, smaller CPU inference, plus OpenVINO comparison.
* Optional persistent storage (Firestore/Cloud Storage) with explicit consent and retention policies.
* Authentication and rate limiting for non-demo deployments.
* A separately validated defect-type classifier for regions flagged as anomalous.
* Drift monitoring of the normal score distribution in production.
