"""One fine-tuning run under the GEO-Bench-2 protocol.

    python -m gb2.train --dataset burn_scars --backbone convnext_large.fb_in22k \
        --bands all --lr 1e-4 --batch-size 16 --seed 0

Protocol (paper, section 3): AdamW, weight decay 0.01, up to 50 epochs, early stopping with
patience 10, random 224 crops + flips for training, tiled inference for validation and test,
UNet decoder for pixel-wise tasks. The test metric is taken from the best-validation checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# Unpinned BLAS/OpenMP pools in every dataloader worker oversubscribe the CPU when several runs
# share a machine, so pin each process to one thread.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

import gb2.backbones.ms_convnext  # noqa: F401  (registers gb2_ms_convnext)
from gb2.data import DATASETS, build_datamodule

# leaderboard metric name -> (validation key, test key) logged by the TerraTorch task
LOG_KEY = {
    "Multiclass_Jaccard_Index": ("val/mIoU", "test/mIoU"),
    "Overall_Accuracy": ("val/Accuracy_Micro", "test/Accuracy_Micro"),
    # micro-averaged, as in TerraTorch 1.0.x; from 1.1 the same name is macro-averaged
    "Multilabel_F1_Score": ("val/Multilabel_F1_Score_Micro", "test/Multilabel_F1_Score_Micro"),
    "RMSE": ("val/RMSE", "test/RMSE"),
    "test_test_map": ("val_map", "test_map"),
    "test_test_segm_map": ("val_segm_map", "test_segm_map"),
}
LOWER_IS_BETTER = {"RMSE"}


@dataclass
class RunConfig:
    dataset: str
    backbone: str = "convnext_large.fb_in22k"
    bands: str = "all"                 # "all" | "rgb"
    stem_init: str = "wavelength"
    temporal: str = "auto"             # attention pooling over dates: "auto" (multi-date sets) | "on" | "off"
    lr: float = 1e-4
    batch_size: int = 16
    seed: int = 0
    epochs: int = 50
    patience: int = 10
    weight_decay: float = 0.01
    drop_path: float = 0.0
    final_norm: str = "auto"           # "auto" (on for classification) | "on" | "off"
    crop: int = 224
    data_root: str = str(Path(__file__).resolve().parents[2] / "data")
    out_dir: str = "runs"
    num_workers: int = 2
    precision: str = "16-mixed"
    tag: str = ""
    compile: str = "off"               # "on" compiles the backbone with torch.compile (speed only)


class EpochLog(L.Callback):
    """One line per validation epoch, so background runs can be followed from their log."""

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        m = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items()
             if k in ("train/loss", "val/loss") or k.endswith(("mIoU", "Accuracy_Micro", "Multilabel_F1_Score", "Multilabel_F1_Score_Micro", "RMSE", "val_map", "val_segm_map"))}
        print(f"epoch {trainer.current_epoch:3d} {json.dumps(m)}", flush=True)


def _multilabel_task_cls():
    """MultiLabelClassificationTask that also logs the micro-averaged F1."""
    from terratorch.tasks import MultiLabelClassificationTask
    from torchmetrics.classification import MultilabelF1Score

    class Task(MultiLabelClassificationTask):
        def configure_metrics(self) -> None:
            super().configure_metrics()
            n = self.hparams["model_args"]["num_classes"]
            for coll in (self.train_metrics, self.val_metrics, *self.test_metrics):
                coll.add_metrics({"Multilabel_F1_Score_Micro": MultilabelF1Score(num_labels=n, average="micro")})

    return Task


def build_task(cfg: RunConfig):
    from terratorch.tasks import (ClassificationTask, MultiLabelClassificationTask, ObjectDetectionTask,
                                  PixelwiseRegressionTask, SemanticSegmentationTask)

    spec = DATASETS[cfg.dataset]
    backbone = dict(
        backbone="gb2_ms_convnext",
        backbone_model_name=cfg.backbone,
        backbone_bands=spec.flat_bands(cfg.bands),
        backbone_stem_init=cfg.stem_init,
        backbone_temporal=cfg.temporal == "on" or (cfg.temporal == "auto" and spec.is_temporal),
        backbone_drop_path_rate=cfg.drop_path,
        backbone_final_norm=cfg.final_norm == "on" or (cfg.final_norm == "auto" and spec.task != "segmentation"),
    )
    common = dict(model_factory="EncoderDecoderFactory", lr=cfg.lr, optimizer="AdamW",
                  optimizer_hparams=dict(weight_decay=cfg.weight_decay, fused=True), plot_on_val=False)
    if spec.task in ("detection", "instance"):
        # protocol: Faster R-CNN (boxes) or Mask R-CNN (instances) on a feature pyramid
        return ObjectDetectionTask(
            model_factory="ObjectDetectionModelFactory",
            model_args=dict(**backbone, framework="mask-rcnn" if spec.task == "instance" else "faster-rcnn",
                            num_classes=spec.num_classes, necks=[{"name": "FeaturePyramidNetworkNeck"}]),
            lr=cfg.lr, optimizer="AdamW", optimizer_hparams=dict(weight_decay=cfg.weight_decay, fused=True),
            boxes_field="bbox_xyxy", labels_field="label", masks_field="mask",
        ), spec
    if spec.task in ("segmentation", "regression"):
        # protocol: UNet decoder; tiled inference at the training crop size for large single-date
        # images (multi-date and small images are evaluated whole, which a ConvNet handles)
        tiled = not spec.is_temporal and spec.img_size > cfg.crop
        tiles = dict(h_crop=cfg.crop, h_stride=cfg.crop - 24, w_crop=cfg.crop, w_stride=cfg.crop - 24,
                     average_patches=True, batch_size=64) if tiled else None
        dense = dict(**backbone, decoder="UNetDecoder", decoder_channels=[512, 256, 128, 64])
        infer = dict(tiled_inference_parameters=tiles, tiled_inference_on_validation=tiled,
                     tiled_inference_on_testing=tiled)
        if spec.task == "regression":
            return PixelwiseRegressionTask(model_args=dense, loss="mse", **infer, **common), spec
        return SemanticSegmentationTask(
            model_args=dict(**dense, num_classes=spec.num_classes), loss="ce",
            ignore_index=-100 if spec.ignore_index is None else spec.ignore_index, **infer, **common,
        ), spec
    # protocol: a single linear layer on the pooled final feature map
    model_args = dict(**backbone, decoder="IdentityDecoder", head_dim_list=[], head_dropout=0.0,
                      num_classes=spec.num_classes)
    if spec.task == "multilabel":
        return _multilabel_task_cls()(model_args=model_args, loss="bce", **common), spec
    return ClassificationTask(model_args=model_args, loss="ce", **common), spec


def run(cfg: RunConfig) -> dict:
    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    task, spec = build_task(cfg)
    if cfg.compile == "on":
        from gb2.backbones.ms_convnext import MSConvNeXt
        for m in task.modules():
            if isinstance(m, MSConvNeXt):
                m.net = torch.compile(m.net)
    dm = build_datamodule(spec, cfg.data_root, cfg.bands, cfg.batch_size, cfg.num_workers, cfg.crop)

    name = f"{cfg.dataset}/{cfg.backbone}-{cfg.bands}-{cfg.stem_init}{cfg.tag}/lr{cfg.lr:.2e}_bs{cfg.batch_size}_s{cfg.seed}"
    out = Path(cfg.out_dir) / name
    monitor, test_key = LOG_KEY[spec.metric]
    mode = "min" if spec.metric in LOWER_IS_BETTER else "max"
    ckpt = ModelCheckpoint(dirpath=out, monitor=monitor, mode=mode, save_top_k=1, filename="best")
    trainer = L.Trainer(
        max_epochs=cfg.epochs, precision=cfg.precision, devices=1, accelerator="gpu",
        callbacks=[EpochLog(), ckpt, EarlyStopping(monitor=monitor, mode=mode, patience=cfg.patience)],
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        default_root_dir=out, log_every_n_steps=10,
    )
    t0 = time.time()
    trainer.fit(task, datamodule=dm)
    best_val = float(ckpt.best_model_score) if ckpt.best_model_score is not None else float("nan")
    test = trainer.test(task, datamodule=dm, ckpt_path="best", verbose=False)[0]
    result = {
        **asdict(cfg), "Metric": spec.metric, "val metric": best_val,
        "test metric": float(test[test_key]), "epochs_run": trainer.current_epoch,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    if ckpt.best_model_path and os.path.exists(ckpt.best_model_path):
        os.remove(ckpt.best_model_path)  # keep disk usage flat; results are in result.json
    print("RESULT", json.dumps(result))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    for f, v in RunConfig.__dataclass_fields__.items():
        if f == "temporal":
            ap.add_argument("--temporal", default="auto", choices=["auto", "on", "off"])
        elif v.type == "bool":
            ap.add_argument(f"--{f.replace('_', '-')}", action="store_true")
        else:
            kw = {"required": True} if f == "dataset" else {"default": v.default}
            ap.add_argument(f"--{f.replace('_', '-')}", type={"int": int, "float": float}.get(v.type, str), **kw)
    run(RunConfig(**vars(ap.parse_args())))


if __name__ == "__main__":
    main()
