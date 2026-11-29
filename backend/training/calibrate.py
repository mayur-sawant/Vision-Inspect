"""Calibrate image- and pixel-level decision thresholds on NORMAL validation images.

    python -m backend.training.calibrate --category capsules

Method ("normal_validation_quantile"):
    * image_threshold = q_img quantile (default 0.99) of anomaly scores of the
      normal validation images -> about 1% expected false alarms on normal parts.
    * pixel_threshold = q_pix quantile (default 0.999) of all normal validation
      anomaly-map pixels -> used for region extraction and the pixel decision.
    * display_range  = [median normal pixel, 2*pixel_threshold - median], so the
      colour map's midpoint is the pixel threshold.

No anomalous images and no test images are used. Scores are raw EfficientAD
values and are NOT probabilities.

Note: the same validation images also provide EfficientAD's 4 internal
map-normalisation quantiles (computed in train.py, as in the paper). Those are
scalar statistics of normal appearance; the final test split stays untouched.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

from backend.training.common import calibration_dir, get_scorer, score_split, write_json
from backend.training.metrics import calibrate_thresholds

METHOD = "normal_validation_quantile"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="capsules")
    p.add_argument("--image-quantile", type=float, default=0.99)
    p.add_argument("--pixel-quantile", type=float, default=0.999)
    p.add_argument("--backend", default="torch", choices=["torch", "onnx", "auto"])
    args = p.parse_args(argv)

    scorer = get_scorer(args.category, args.backend)
    cfg = scorer.config
    val = score_split(scorer, args.category, "val")
    if val.labels.any():
        raise SystemExit("Validation split contains anomalous images; calibration must use normal images only.")

    cal = calibrate_thresholds(val.scores, val.maps, args.image_quantile, args.pixel_quantile)
    out = {
        "category": args.category,
        "model_version": cfg["model_version"],
        "method": METHOD,
        "method_description": (
            f"image_threshold = {args.image_quantile} quantile of normal validation scores; "
            f"pixel_threshold = {args.pixel_quantile} quantile of normal validation map pixels"
        ),
        **cal,
        "preprocessing": cfg["preprocessing"],
        "data": {"split": "val", "n_images": int(val.scores.size), "labels": "normal only"},
        "scored_with": scorer.runtime,
        "created_at": datetime.now(UTC).isoformat(),
        "note": "Raw anomaly scores are not probabilities.",
    }
    path = calibration_dir(args.category) / "calibration.json"
    write_json(path, out)
    print(f"Wrote {path}")
    print(f"  image_threshold = {out['image_threshold']:.6f}   pixel_threshold = {out['pixel_threshold']:.6f}")
    s = out["normal_validation_scores"]
    print(f"  normal val scores: n={s['n']} mean={s['mean']:.5f} std={s['std']:.5f} max={s['max']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
