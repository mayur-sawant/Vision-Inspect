"""Publish serving artifacts to a Hugging Face Hub model repository.

    # dry run (default): show what would be uploaded
    python scripts/publish_model.py --repo-id <user>/visioninspect-efficientad
    # upload (needs a write token in HF_TOKEN)
    python scripts/publish_model.py --repo-id <user>/visioninspect-efficientad --yes

Uploads, per category: model.onnx, model_config.json, training_metadata.json,
export_report.json, calibration.json, evaluation.json, evaluation_report.md and
a generated model card (README.md). Never uploads dataset images, checkpoints
or PyTorch weights. Refuses to publish an ONNX model whose export verification
did not pass, or a model that has not been calibrated.

After uploading, pin the printed commit hash in MODEL_REVISION for deployments.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

FILES = [
    ("model/{c}/model.onnx", True),
    ("model/{c}/model_config.json", True),
    ("model/{c}/training_metadata.json", True),
    ("model/{c}/export_report.json", True),
    ("calibration/{c}/calibration.json", True),
    ("evaluation/{c}/evaluation.json", False),
    ("evaluation/{c}/evaluation_report.md", False),
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_card(categories: list[str]) -> str:
    rows, details = [], []
    for c in categories:
        cfg = _load(ART / "model" / c / "model_config.json")
        meta = _load(ART / "model" / c / "training_metadata.json")
        ev_path = ART / "evaluation" / c / "evaluation.json"
        m = _load(ev_path)["metrics"] if ev_path.is_file() else {}

        def f(k):
            v = m.get(k)
            return f"{v:.4f}" if isinstance(v, (int, float)) else "not evaluated"

        rows.append(f"| {c} | `{cfg['model_version']}` | {f('image_auroc')} | {f('pixel_auroc')} | {f('f1')} |")
        details.append(f"- **{c}**: {meta['training']['global_steps']} steps on {meta['training']['device']}, "
                       f"{meta['dataset']['train_images']} normal training images, "
                       f"{meta['dataset']['val_images']} normal validation images.")
    return "\n".join([
        "---",
        "license: cc-by-4.0",
        "library_name: onnx",
        "tags: [anomaly-detection, efficientad, anomalib, industrial-inspection, visa, onnx]",
        "---",
        "",
        "# VisionInspect - EfficientAD anomaly detection (VisA)",
        "",
        "Unsupervised visual anomaly detection models (EfficientAD, trained with Anomalib) exported to ONNX for",
        "CPU inference in the VisionInspect application. Each model learned **normal** product appearance only and",
        "outputs a raw anomaly score plus a pixel anomaly map. It does **not** classify defect types.",
        "",
        "| Category | Version | Image AUROC | Pixel AUROC | F1 @ calibrated thr. |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "Metrics are measured on the held-out official VisA 1cls test split; thresholds are calibrated on",
        "normal validation images only (see `calibration/<category>/calibration.json`).",
        "",
        "## Training", "", *details, "",
        "## Files",
        "",
        "- `model/<category>/model.onnx` - input `input` float32 1x3xHxW in [0,1] (RGB, resized with OpenCV",
        "  INTER_AREA; ImageNet normalisation happens inside the graph); outputs `anomaly_map`, `pred_score`.",
        "- `model/<category>/model_config.json` - preprocessing contract and model version.",
        "- `calibration/<category>/calibration.json` - decision thresholds and normal score statistics.",
        "- `evaluation/<category>/evaluation.json` - test metrics.",
        "",
        "## Dataset attribution",
        "",
        "Trained on the **Visual Anomaly (VisA)** dataset by Amazon, released under CC BY 4.0:",
        "Zou, Y., Jeong, J., Pemula, L., Zhang, D., Dabeer, O. *SPot-the-Difference Self-Supervised Pre-training",
        "for Anomaly Detection and Segmentation*, ECCV 2022. https://github.com/amazon-research/spot-diff",
        "No dataset images are included in this repository.",
        "",
        "## Limitations",
        "",
        "- Scores are not probabilities; thresholds may need re-calibration for other cameras or lighting.",
        "- Valid only for the trained product category and imaging conditions similar to VisA.",
        "- Decision support only; critical quality decisions need qualified human review.",
        "",
    ])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default=os.environ.get("MODEL_REPO_ID"))
    p.add_argument("--category", action="append", default=None)
    p.add_argument("--private", action="store_true")
    p.add_argument("--yes", action="store_true", help="Actually upload (otherwise dry run)")
    args = p.parse_args()
    if not args.repo_id:
        p.error("--repo-id (or MODEL_REPO_ID) is required")

    categories = args.category or sorted(d.name for d in (ART / "model").iterdir() if (d / "model.onnx").is_file()) \
        if (ART / "model").is_dir() else []
    if not categories:
        print("No exported models found under artifacts/model/*/model.onnx")
        return 1

    staging = Path(tempfile.mkdtemp(prefix="visioninspect-hf-"))
    try:
        for c in categories:
            report = ART / "model" / c / "export_report.json"
            if not report.is_file() or not _load(report)["verification"]["passed"]:
                print(f"[{c}] export verification missing or failed - refusing to publish")
                return 1
            cfg = _load(ART / "model" / c / "model_config.json")
            cal = ART / "calibration" / c / "calibration.json"
            if not cal.is_file() or _load(cal)["model_version"] != cfg["model_version"]:
                print(f"[{c}] calibration missing or for a different model version - refusing to publish")
                return 1
            for pattern, required in FILES:
                src = ART / pattern.format(c=c)
                if not src.is_file():
                    if required:
                        print(f"[{c}] missing required file {src.relative_to(ROOT)}")
                        return 1
                    continue
                dst = staging / pattern.format(c=c)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        (staging / "README.md").write_text(model_card(categories), encoding="utf-8")

        files = sorted(str(f.relative_to(staging)).replace("\\", "/") for f in staging.rglob("*") if f.is_file())
        total = sum((staging / f).stat().st_size for f in files) / 2**20
        print(f"Repository: {args.repo_id} ({'private' if args.private else 'public'})")
        for f in files:
            print(f"  {f}")
        print(f"Total: {total:.1f} MB")
        if not args.yes:
            print("Dry run only. Re-run with --yes to upload (requires HF_TOKEN with write access).")
            return 0

        token = os.environ.get("HF_TOKEN")
        if not token:
            print("HF_TOKEN is not set.")
            return 1
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        info = api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=str(staging),
                                 commit_message=f"Publish VisionInspect models: {', '.join(categories)}")
        sha = getattr(info, "oid", None) or str(info)
        print(f"Uploaded. Pin this revision in deployments: MODEL_REVISION={sha}")
        return 0
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
