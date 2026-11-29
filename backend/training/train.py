"""Train EfficientAD on normal images of one VisA category.

    python -m backend.training.train --category capsules
    python -m backend.training.train --category capsules --max-steps 3000 --device auto

Outputs (artifacts/model/<category>/):
    efficientad_weights.pt   trained weights + normalisation buffers (not committed)
    model_config.json        architecture, preprocessing contract, model version
    training_metadata.json   data counts, hyper-parameters, timings, environment
    logs/                    Lightning CSV logs (per-step losses)
    checkpoints/last.ckpt    Lightning checkpoint (resume / audit; not committed)
    train.log                console log
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from backend.app.services.preprocessing import PreprocessConfig
from backend.training.common import PROJECT_ROOT, environment_info, model_dir, resolve_device, write_json

logger = logging.getLogger("visioninspect.train")

WEIGHTS_FILE = "efficientad_weights.pt"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="capsules")
    p.add_argument("--model-size", default="small", choices=["small", "medium"])
    p.add_argument("--image-size", type=int, default=256, help="Square input resolution (multiple of 64)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimiser steps (-1 = epochs only)")
    p.add_argument("--batch-size", type=int, default=1, help="Training batch size (EfficientAD requires 1)")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--imagenet-dir", type=Path, default=PROJECT_ROOT / "datasets" / "imagenette")
    p.add_argument("--version-tag", default=None, help="Override the generated model version string")
    p.add_argument("--limit-train", type=int, default=None,
                   help="Use only the first N training images (pipeline smoke tests only)")
    p.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True,
                   help="Let cuDNN pick the fastest conv algorithms for the fixed input size (GPU only; "
                        "~6x faster on an MX250, uses more GPU memory, one-time tuning pause at start)")
    p.add_argument("--keep-awake", action=argparse.BooleanOptionalAction, default=True,
                   help="Ask Windows not to sleep while training (no effect on other systems)")
    return p.parse_args(argv)


def _keep_awake(enable: bool) -> None:
    """Prevent system sleep for the lifetime of this process (Windows only, no settings changed)."""
    if not enable or sys.platform != "win32":
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.image_size % 64:
        raise SystemExit("--image-size must be a multiple of 64 for EfficientAD")
    if args.batch_size != 1:
        raise SystemExit("EfficientAD (anomalib) trains with batch size 1, as in the original paper.")

    import lightning.pytorch as pl
    import torch
    from anomalib.models import EfficientAd
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    from backend.training.dataset import VisaDataModule, load_manifest

    out_dir = model_dir(args.category)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "train.log", mode="w")])

    if args.threads:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    pl.seed_everything(args.seed, workers=True)
    use_benchmark = device == "cuda" and args.cudnn_benchmark
    _keep_awake(args.keep_awake)
    logger.info("Device: %s | torch threads: %d | cudnn.benchmark: %s", device, torch.get_num_threads(),
                use_benchmark)

    manifest = load_manifest(args.category)
    preprocess = PreprocessConfig(image_size=(args.image_size, args.image_size))
    dm = VisaDataModule(manifest, preprocess, train_batch_size=1, eval_batch_size=args.eval_batch_size,
                        num_workers=args.num_workers, limit_train=args.limit_train)
    if args.limit_train:
        logger.warning("--limit-train %d: SMOKE TEST ONLY, the resulting model is not usable", args.limit_train)
    logger.info("Train (normal): %d | Val (normal): %d | Test: %d (held out, unused here)",
                len(dm.train_data), len(dm.val_data), len(dm.test_data))

    model = EfficientAd(
        imagenet_dir=args.imagenet_dir,
        model_size=args.model_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        # Preprocessing is done by our shared module; evaluation by evaluate.py.
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    trainer = pl.Trainer(
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        max_epochs=args.epochs,
        max_steps=args.max_steps,
        limit_val_batches=0,  # quantiles are computed explicitly after training (below)
        num_sanity_val_steps=0,
        logger=CSVLogger(out_dir, name="logs"),
        callbacks=[ModelCheckpoint(dirpath=out_dir / "checkpoints", save_last=True, save_top_k=0)],
        log_every_n_steps=25,
        default_root_dir=out_dir,
        deterministic=False,
        benchmark=use_benchmark,
    )

    t0 = time.time()
    trainer.fit(model, datamodule=dm)
    train_seconds = time.time() - t0

    # EfficientAD map normalisation: 90% / 99.5% quantiles of student and AE maps
    # on NORMAL validation images (as in the paper), computed with final weights.
    model.eval()
    quantiles = model.map_norm_quantiles(dm.val_dataloader())
    model.model.quantiles.update(quantiles)
    logger.info("Map quantiles: %s", {k: round(float(v), 5) for k, v in quantiles.items()})

    torch.save(model.model.state_dict(), out_dir / WEIGHTS_FILE)

    created = datetime.now(UTC)
    version = args.version_tag or f"efficientad-{args.model_size[0]}-{args.category}-{created:%Y%m%d%H%M}"
    metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    write_json(out_dir / "model_config.json", {
        "model_name": f"EfficientAD-{args.model_size[0].upper()}",
        "model_version": version,
        "category": args.category,
        "framework": "anomalib",
        "architecture": {"name": "EfficientAd", "model_size": args.model_size, "teacher_out_channels": 384,
                         "padding": False, "pad_maps": True},
        "weights_file": WEIGHTS_FILE,
        "preprocessing": preprocess.to_dict(),
        "preprocessing_note": "ImageNet mean/std normalisation is applied inside the network.",
        "outputs": {"anomaly_map": "1x1xHxW raw anomaly map", "pred_score": "max of anomaly_map"},
        "created_at": created.isoformat(),
    })
    write_json(out_dir / "training_metadata.json", {
        "model_version": version,
        "category": args.category,
        "dataset": {"name": "VisA", "license": "CC BY 4.0", "counts": manifest["counts"],
                    "validation_split": manifest["validation_split"], "train_images": len(dm.train_data),
                    "val_images": len(dm.val_data)},
        "training": {"device": device, "epochs_completed": trainer.current_epoch,
                     "global_steps": trainer.global_step, "seconds": round(train_seconds, 1),
                     "final_metrics": metrics, "imagenet_penalty_dataset": "Imagenette (fast.ai, Apache-2.0)"},
        "hyperparameters": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "map_quantiles": {k: float(v) for k, v in quantiles.items()},
        "environment": environment_info(),
        "created_at": created.isoformat(),
    })
    logger.info("Saved %s (%d steps, %.1f min). Next: python -m backend.training.calibrate --category %s",
                version, trainer.global_step, train_seconds / 60, args.category)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
