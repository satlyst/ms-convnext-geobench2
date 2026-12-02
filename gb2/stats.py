"""Measure per-band mean and standard deviation on a dataset's training split.

    python -m gb2.stats --dataset cloudsen12            # writes gb2/stats/cloudsen12_{all,rgb}.json
    python -m gb2.stats --all

Statistics are taken on whatever the benchmark datamodule returns, so standardising with them
gives z-scored inputs regardless of what the datamodule did. NaNs are treated as zero, as in
training. The files are small and committed, so every machine uses identical numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")

import torch

from gb2.data import DATASETS, STATS_DIR, Prepare, build_datamodule


def measure(dataset: str, which: str, root: str, max_samples: int = 2000, num_workers: int = 4) -> dict:
    spec = DATASETS[dataset]
    dm = build_datamodule(spec, root, which, batch_size=16, num_workers=num_workers, standardise=False)
    dm.setup("fit")
    merge = Prepare(spec, which, train=False)
    n, s, ss, seen = 0, 0.0, 0.0, 0
    for batch in dm.train_dataloader():
        x = merge(batch)["image"].double()
        first_key = next(k for k in batch if k.startswith("image"))
        x = x.transpose(0, -3).flatten(1)          # (bands, everything else)
        s, ss, n = s + x.sum(1), ss + (x * x).sum(1), n + x.shape[1]
        seen += batch[first_key].shape[0]
        if seen >= max_samples:
            break
    mean = s / n
    std = (ss / n - mean * mean).clamp_min(0).sqrt()
    return {"dataset": dataset, "bands": spec.flat_bands(which), "samples": seen,
            "mean": [float(v) for v in mean], "std": [float(v) for v in std]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data-root", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    STATS_DIR.mkdir(exist_ok=True)
    for ds in (list(DATASETS) if args.all else args.dataset):
        for which in ("all", "rgb"):
            out = STATS_DIR / f"{ds}_{which}.json"
            try:
                r = measure(ds, which, args.data_root, num_workers=args.num_workers)
            except Exception as e:  # report and continue with the other datasets
                print(f"FAILED {ds}/{which}: {type(e).__name__}: {e}", flush=True)
                continue
            out.write_text(json.dumps(r, indent=1))
            print(f"{ds}/{which}: {r['samples']} samples, mean {[round(m, 2) for m in r['mean']]} "
                  f"std {[round(m, 2) for m in r['std']]}", flush=True)


if __name__ == "__main__":
    main()
