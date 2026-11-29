# Evaluation report - capsules

* Model: `efficientad-s-capsules-202611212139` (EfficientAD-S, runtime onnxruntime)
* Evaluated: 2026-11-21T21:46:52.341766+00:00
* Test split: 160 images (60 normal / 100 anomalous)

| Metric | Value |
|---|---|
| Image AUROC | 0.6902 |
| Pixel AUROC | 0.9240 |
| AUPRO (FPR<=0.3) | 0.6031 |
| Precision @ calibrated threshold | 0.9565 |
| Recall @ calibrated threshold | 0.2200 |
| F1 @ calibrated threshold | 0.3577 |
| Pixel F1 / IoU @ pixel threshold | 0.2730 / 0.1581 |
| Oracle best F1 (reference only) | 0.7692 |

Confusion matrix (positive = anomalous): TP=22 FP=1 TN=59 FN=78

Calibrated image threshold: 0.272065 (normal_validation_quantile)

Metrics measured on the held-out VisA test split. Thresholds were calibrated on normal validation images only. Oracle best-F1 uses test labels and is for reference only.
