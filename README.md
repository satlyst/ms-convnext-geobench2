# MS-ConvNeXt for GEO-Bench-2

Code behind Satlyst's entries on the
[GEO-Bench-2 leaderboard](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard).

**MS-ConvNeXt** is the ImageNet-22k ConvNeXt from `timm` with two changes at its edges, and no
additional pretraining:

- **All-band stem.** The first convolution is widened from three input channels to every band a
  dataset provides (Sentinel-2, Sentinel-1, Landsat, elevation, ...). The new kernels are
  initialised from the pretrained RGB kernels; the submitted models repeat them cyclically.
- **Attention pooling over dates.** Multi-date inputs are encoded date by date and fused at each
  pyramid level by a per-pixel attention over time that starts out as the plain mean.

The backbone still returns four feature maps (strides 4, 8, 16, 32), so the benchmark's fixed
decoders (linear head, UNet, Faster/Mask R-CNN with FPN) are used unchanged.

## Results

Classification capability, ConvNeXt-L (`convnext_large.fb_in22k`), full fine-tuning under the
benchmark protocol: 16 hyperparameter trials per dataset, then 5 seeds at the selected setting.

| Dataset | Metric | Test, mean ± sd over 5 seeds | Selected lr | Batch size |
|---|---|---|---|---|
| BigEarthNet V2 (`benv2`) | Multilabel F1 | 0.759 ± 0.002 | 2.27e-5 | 32 |
| ForestNet (`forestnet`) | Overall accuracy | 0.595 ± 0.003 | 1.54e-6 | 32 |
| So2Sat (`so2sat`) | Overall accuracy | 0.603 ± 0.018 | 1.08e-5 | 8 |
| TreeSatAI (`treesatai`) | Multilabel F1 | 0.640 ± 0.004 | 8.13e-6 | 8 |

Scored with the leaderboard repository's own code, this gives a Classification capability score
of 81.5 (normalised interquartile mean). The per-seed numbers, in the leaderboard's submission
format, are in [`results/classification/`](results/classification).

Results for the other capability groups will be added as their runs finish.

## Layout

```
gb2/
  backbones/
    ms_convnext.py   the backbone, registered in TerraTorch as `gb2_ms_convnext`
    spectral.py      inflation of an RGB stem to any band set (cyclic, wavelength, zero, hybrid)
    temporal.py      attention pooling over dates
  data.py            dataset registry, modality merge, per-band standardisation, augmentation
  stats.py           measures per-band statistics on a training split
  stats/             the measured statistics (committed, so every machine uses the same numbers)
  train.py           one fine-tuning run under the benchmark protocol
  sweep.py           the full protocol: Optuna search, then repeated seeds
  export.py          writes a leaderboard submission from a finished sweep
  analysis/
    leaderboard.py   offline reproduction of the leaderboard scoring
tools/
  worker.sh          minimal queue runner for running many jobs on one machine
results/             submitted result files
```

## Setup

Tested with Python 3.12, PyTorch 2.11 (CUDA 12.8) and the package versions pinned in
`requirements.txt`.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# the benchmark's dataset loaders
git clone https://github.com/The-AI-Alliance/GEO-Bench-2.git ../GEO-Bench-2
pip install --no-deps -e ../GEO-Bench-2
```

The submitted results were produced with the unmodified loaders at commit `d7ae6aa`.

### Data

Each dataset is a Hugging Face dataset repository under `aialliance/`. By default the code looks
for them in `../data/<dataset>/`; `gb2.train` takes `--data-root` for another location.

```bash
hf download aialliance/forestnet --repo-type dataset --local-dir ../data/forestnet
```

All 18 datasets together are about 345 GB.

## Usage

Run everything from the repository root.

```bash
# one fine-tuning run
python -m gb2.train --dataset forestnet --backbone convnext_large.fb_in22k \
    --bands all --stem-init cyclic --drop-path 0.3 --lr 1.5e-6 --batch-size 32 --seed 0
```

Each run writes `result.json` (validation and test metric, settings, timings) under `runs/`.
`--bands rgb` gives the RGB-only baseline for comparison.

### Full protocol for one dataset

The protocol is 16 Optuna TPE trials (10 for detection) over the learning rate (1e-6 to 1e-3,
log scale) and the batch size (8, 16, 32), then the best validation setting repeated with 5
seeds. Every call below is exactly one training run, so runs can be executed in parallel or
through a queue; they share an Optuna journal file under `sweeps/<name>/<dataset>/`.

```bash
python -m gb2.sweep trial --name cls_l --dataset forestnet --backbone convnext_large.fb_in22k   # x16
python -m gb2.sweep seed  --name cls_l --dataset forestnet --backbone convnext_large.fb_in22k --seed 0   # seeds 0-4
python -m gb2.sweep status --name cls_l
```

To run them as a queue on one machine:

```bash
python -m gb2.sweep jobs --name cls_l --dataset forestnet --backbone convnext_large.fb_in22k \
    --phase both --out ../queue
nohup bash tools/worker.sh > /dev/null 2>&1 &      # progress in ../logs/status.txt
```

Seed jobs wait for the search to finish and replace failed trials, so trials and seeds can be
queued together.

### Export and score

```bash
python -m gb2.export --name cls_l --out submission/ \
    --backbone-key my_ms_convnext_large --display-name "MS-ConvNeXt-L" --size 230M

git clone https://github.com/The-AI-Alliance/GEO-Bench-2-Leaderboard.git ../GEO-Bench-2-Leaderboard
python -m gb2.analysis.leaderboard --leaderboard ../GEO-Bench-2-Leaderboard \
    --ours submission/results_and_parameters.csv
```

`gb2.analysis.leaderboard` applies the leaderboard's per-dataset normalisation and interquartile
mean to the published result files plus your own.

## Implementation notes

- **Inputs are standardised in this code, not by the loaders.** The modality tensors a datamodule
  returns are concatenated in a fixed order and z-scored per band with statistics measured on the
  training split (`gb2/stats/`). To recompute them: `python -m gb2.stats --dataset <name>`.
- **Classification keeps ConvNeXt's pretrained final normalisation** before the linear head, and
  uses drop-path 0.3.
- **Training settings** follow the benchmark paper: AdamW, weight decay 0.01, up to 50 epochs,
  early stopping with patience 10, 224-pixel random crops and flips for training, mixed precision.
- **TreeSatAI aerial bands.** The upstream loader labels the aerial channels red, green, blue,
  NIR while the files are stored NIR, green, blue, red
  ([issue #139](https://github.com/The-AI-Alliance/GEO-Bench-2/issues/139)). This code feeds all
  four aerial bands, so the only effect is which pretrained kernel initialises which band.
- **EverWatch.** Boxes with a missing species name are ignored instead of crashing the loader
  ([issue #141](https://github.com/The-AI-Alliance/GEO-Bench-2/issues/141)).

## Acknowledgements

Built on [GEO-Bench-2](https://github.com/The-AI-Alliance/GEO-Bench-2),
[TerraTorch](https://github.com/IBM/terratorch), [timm](https://github.com/huggingface/pytorch-image-models)
and [Optuna](https://optuna.org).

## License

Apache License 2.0, see [LICENSE](LICENSE). The pretrained ConvNeXt weights and the benchmark
datasets are distributed by their authors under their own licenses.
