"""Write a GEO-Bench-2 leaderboard submission from a finished sweep.

    python -m gb2.export --name xl_v1 --out submission/ --display-name "MS-ConvNeXt-XL" --size 350M

Collects ``sweeps/<name>/<dataset>/seed_*.json`` (written by ``gb2.sweep seed``) and produces
``results_and_parameters.csv`` and ``additional_info.json`` in the format the leaderboard
repository validates. The CSV is also what ``gb2.analysis.leaderboard --ours`` reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gb2.data import DATASETS

DECODER = {"segmentation": "UNet", "regression": "UNet", "classification": "Linear",
           "multilabel": "Linear", "detection": "FasterRCNN-FPN", "instance": "MaskRCNN-FPN"}


def collect(name: str, backbone_key: str) -> pd.DataFrame:
    rows = []
    for f in sorted(Path("sweeps", name).glob("*/seed_*.json")):
        r = json.loads(f.read_text())
        spec = DATASETS[r["dataset"]]
        rows.append({
            "dataset": r["dataset"], "Metric": r["Metric"], "experiment_name": f"{name}_{backbone_key}",
            "partition name": "100%", "backbone": backbone_key, "decoder": DECODER[spec.task],
            "batch_size_selection": "optimized", "frozen_or_full_ft": "full_ft",
            "early_stop_patience": int(r["patience"]), "n_trials": int(r["n_trials"]), "Seed": int(r["seed"]),
            "data_percentages": 100, "batch_size": int(r["batch_size"]),
            "weight_decay": float(r["weight_decay"]), "lr": float(r["lr"]), "test metric": float(r["test metric"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="xl_v1")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--backbone-key", default="satlyst_ms_convnext_xlarge")
    ap.add_argument("--display-name", default="MS-ConvNeXt-XL (Satlyst)")
    ap.add_argument("--size", default="350M")
    ap.add_argument("--paper", default="N/A")
    ap.add_argument("--code", default="N/A")
    ap.add_argument("--license", default="N/A")
    ap.add_argument("--base", default="ConvNeXt-XL pretrained on ImageNet-22k (timm convnext_xlarge.fb_in22k)",
                    help="base model sentence for the new-model comment")
    ap.add_argument("--note", default="", help="extra sentences appended to the submission information")
    args = ap.parse_args()

    df = collect(args.name, args.backbone_key)
    if df.empty:
        raise SystemExit(f"no finished seed runs under sweeps/{args.name}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results_and_parameters.csv", index=False)
    info = {
        "Paper Link": args.paper, "Code Repository Link ": args.code, "License": args.license,
        "Number of HPO trials": "16 (10 for detection and instance segmentation)",
        "Additional information about submission": (
            "Full fine-tuning under the GEO-Bench-2 protocol: Optuna TPE over learning rate (1e-6 to 1e-3) "
            "and batch size (8, 16, 32), best validation setting repeated with 5 seeds; AdamW, weight decay "
            "0.01, up to 50 epochs, early stopping patience 10. Inputs are standardised per band with "
            "training-split statistics." + (" " + args.note if args.note else "")),
        "Comments on new models in submission": (
            f"{args.base} with its first layer "
            "inflated to all input bands (RGB kernels repeated cyclically) and attention pooling over dates "
            "for multi-date inputs. No additional pretraining."),
        "New model info": [{"model_display_name": args.display_name, "model_size": args.size,
                            "unique_backbone_key": args.backbone_key}],
    }
    (out / "additional_info.json").write_text(json.dumps(info, indent=2))
    per = df.groupby("dataset")["Seed"].nunique()
    print(f"wrote {len(df)} rows for {df['dataset'].nunique()} datasets to {out}")
    short = per[per < 5]
    if len(short):
        print("datasets with fewer than 5 seeds:", dict(short))


if __name__ == "__main__":
    main()
