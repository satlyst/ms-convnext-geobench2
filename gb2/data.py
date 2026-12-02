"""Dataset registry and input pipeline for GEO-Bench-2.

The benchmark datamodules return one tensor per modality (``image_s2``, ``image_s1``, ...) and
are not uniform: some return unnormalised data (CloudSen12 is never z-scored upstream). We
therefore own the last step ourselves, on the GPU, identically for every dataset:

1. concatenate the modality tensors, in a fixed order, into a single ``image``;
2. standardise every band with statistics measured on the training split (``gb2.stats``),
   which yields z-scored inputs whether or not the datamodule already normalised them;
3. apply the protocol's training augmentation (random crop for pixel-wise tasks, flips).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

STATS_DIR = Path(__file__).parent / "stats"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    datamodule: str                       # class name in geobench_v2.datamodules
    task: str                             # segmentation | classification | multilabel | regression |
                                          # detection | instance
    num_classes: int
    metric: str                           # leaderboard metric name
    # modality key -> band names, in the order they are concatenated. Key "image" means the
    # datamodule takes a flat band list and already returns a single tensor.
    all_bands: dict[str, tuple[str, ...]]
    rgb_bands: dict[str, tuple[str, ...]]  # what an RGB-only backbone receives (R, G, B)
    img_size: int = 512
    ignore_index: int | None = None
    dm_kwargs: dict = field(default_factory=dict)
    # Temporal layout of what the datamodule returns:
    #   None    single date, (B, C, H, W) per modality
    #   "CTHW"  every modality is (B, C, T, H, W)
    #   tuple   one entry per date, each a tuple of batch keys concatenated for that date
    #           (the band dicts then describe one date, using the keys of the first entry)
    temporal: object = None
    band_order_override: object = None    # datamodule ``band_order`` when it cannot be derived

    @property
    def is_temporal(self) -> bool:
        return self.temporal is not None

    def bands(self, which: str) -> dict[str, tuple[str, ...]]:
        return self.all_bands if which == "all" else self.rgb_bands

    def flat_bands(self, which: str) -> list[str]:
        return [b for bs in self.bands(which).values() for b in bs]


S2_10 = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
S2_12 = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
RGB_S2 = ("B04", "B03", "B02")
SEG, CLS, MLC, REG = "Multiclass_Jaccard_Index", "Overall_Accuracy", "Multilabel_F1_Score", "RMSE"
DET, INST = "test_test_map", "test_test_segm_map"
PLANET = ("red", "green", "blue", "nir")

_SPECS = [
    # ---- pixel-wise, single date
    DatasetSpec("burn_scars", "GeoBenchBurnScarsDataModule", "segmentation", 2, SEG,
                {"image": ("B02", "B03", "B04", "B8A", "B11", "B12")}, {"image": RGB_S2}, ignore_index=2),
    DatasetSpec("cloudsen12", "GeoBenchCloudSen12DataModule", "segmentation", 4, SEG,
                {"image": S2_12}, {"image": RGB_S2}),
    DatasetSpec("caffe", "GeoBenchCaFFeDataModule", "segmentation", 4, SEG,
                {"image": ("gray",)}, {"image": ("gray",)}),
    DatasetSpec("flair2", "GeoBenchFLAIR2DataModule", "segmentation", 13, SEG,
                {"image": ("red", "green", "blue", "nir", "elevation")}, {"image": ("red", "green", "blue")}),
    DatasetSpec("spacenet2", "GeoBenchSpaceNet2DataModule", "segmentation", 3, SEG,
                {"image": ("coastal", "blue", "green", "yellow", "red", "red_edge", "nir1", "nir2")},
                {"image": ("red", "green", "blue")}),
    DatasetSpec("spacenet7", "GeoBenchSpaceNet7DataModule", "segmentation", 3, SEG,
                {"image": ("red", "green", "blue")}, {"image": ("red", "green", "blue")}),
    # ---- classification
    DatasetSpec("benv2", "GeoBenchBENV2DataModule", "multilabel", 19, MLC,
                {"image_s2": S2_12, "image_s1": ("VV", "VH")}, {"image_s2": RGB_S2}, img_size=224),
    DatasetSpec("so2sat", "GeoBenchSo2SatDataModule", "classification", 17, CLS,
                {"image_s2": S2_10, "image_s1": ("VV", "VH")}, {"image_s2": RGB_S2}, img_size=224),
    DatasetSpec("forestnet", "GeoBenchForestnetDataModule", "classification", 12, CLS,
                {"image": ("B02", "B03", "B04", "B8A", "B11", "B12")}, {"image": RGB_S2}, img_size=224),
    DatasetSpec("treesatai", "GeoBenchTreeSatAIDataModule", "multilabel", 15, MLC,
                {"image_aerial": ("r", "g", "b", "nir"),
                 "image_s2": ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09")},
                {"image_aerial": ("r", "g", "b")}, img_size=224),
    # ---- object detection / instance segmentation (num_classes includes background)
    DatasetSpec("everwatch", "GeoBenchEverWatchDataModule", "detection", 9, DET,
                {"image": ("red", "green", "blue")}, {"image": ("red", "green", "blue")}),
    DatasetSpec("nzcattle", "GeoBenchNZCattleDataModule", "detection", 2, DET,
                {"image": ("red", "green", "blue")}, {"image": ("red", "green", "blue")}),
    DatasetSpec("substation", "GeoBenchSubstationDataModule", "instance", 2, INST,
                {"image": ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")},
                {"image": RGB_S2}, img_size=228),
    # ---- pixel-wise, multi-date
    DatasetSpec("fotw", "GeoBenchFieldsOfTheWorldDataModule", "segmentation", 3, SEG,
                {"image_a": PLANET}, {"image_a": ("red", "green", "blue")}, img_size=256,
                ignore_index=3,   # label 3 = unknown (presence-only regions), absent from the class list
                temporal=(("image_a",), ("image_b",)), band_order_override="flat"),
    DatasetSpec("kuro_siwo", "GeoBenchKuroSiwoDataModule", "segmentation", 4, SEG,
                {"image_pre_1": ("vv", "vh"), "image_dem": ("dem",)},
                {"image_pre_1": ("vv", "vh"), "image_dem": ("dem",)}, img_size=224, ignore_index=0,
                temporal=(("image_pre_1", "image_dem"), ("image_pre_2", "image_dem"), ("image_post", "image_dem")),
                band_order_override={"sar": ["vv", "vh"], "dem": ["dem"]}),
    DatasetSpec("pastis", "GeoBenchPASTISDataModule", "segmentation", 20, SEG,
                {"image_s2": S2_10, "image_s1_asc": ("VV_asc", "VH_asc")}, {"image_s2": RGB_S2},
                img_size=128, ignore_index=19, temporal="CTHW", dm_kwargs={"num_time_steps": 7}),
    DatasetSpec("dynamic_earthnet", "GeoBenchDynamicEarthNetDataModule", "segmentation", 7, SEG,
                {"image_planet": PLANET}, {"image_planet": ("red", "green", "blue")},
                temporal="CTHW", dm_kwargs={"temporal_setting": "weekly"}),
    DatasetSpec("biomassters", "GeoBenchBioMasstersDataModule", "regression", 1, REG,
                {"image_s2": S2_10, "image_s1": ("VV_asc", "VH_asc", "VV_desc", "VH_desc")},
                {"image_s2": RGB_S2}, img_size=256, temporal="CTHW", dm_kwargs={"num_time_steps": 7}),
]
DATASETS: dict[str, DatasetSpec] = {s.name: s for s in _SPECS}


def dm_band_order(spec: DatasetSpec, which: str):
    """The ``band_order`` argument the datamodule expects: flat list or {modality: bands}."""
    bands = spec.bands(which)
    if spec.band_order_override == "flat":
        return list(next(iter(bands.values())))
    if spec.band_order_override is not None:
        return spec.band_order_override
    if list(bands) == ["image"]:
        return list(bands["image"])
    return {k.removeprefix("image_"): list(v) for k, v in bands.items()}


def load_stats(dataset: str, which: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    f = STATS_DIR / f"{dataset}_{which}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return torch.tensor(d["mean"]), torch.tensor(d["std"])


class Prepare(nn.Module):
    """GPU-side batch preparation: merge modalities, standardise, augment (see module docstring)."""

    def __init__(self, spec: DatasetSpec, which: str, train: bool, crop: int = 224,
                 stats: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.keys = list(spec.bands(which))
        self.temporal = spec.temporal
        self.task, self.train, self.crop = spec.task, train, crop
        if stats is not None:
            self.register_buffer("mean", stats[0].view(-1, 1, 1), persistent=False)
            self.register_buffer("std", stats[1].clamp_min(1e-6).view(-1, 1, 1), persistent=False)
        else:
            self.mean = self.std = None

    def merge(self, batch: dict) -> torch.Tensor:
        """Single tensor (B, C, H, W), or (B, T, C, H, W) for multi-date datasets."""
        if self.temporal is None:
            return torch.cat([batch[k] for k in self.keys], dim=-3)
        if self.temporal == "CTHW":
            return torch.cat([batch[k] for k in self.keys], dim=1).transpose(1, 2)
        first = self.temporal[0]
        dates = [torch.cat([batch[k] for k, k0 in zip(date, first) if k0 in self.keys], dim=-3)
                 for date in self.temporal]
        return torch.stack(dates, dim=1)

    @torch.no_grad()
    def forward(self, batch: dict) -> dict:
        img = torch.nan_to_num(self.merge(batch).float())
        if self.mean is not None:
            img = (img - self.mean.to(img.device)) / self.std.to(img.device)
        if torch.is_tensor(batch.get("mask")) and batch["mask"].ndim == 4:      # label repeated per date
            batch = {**batch, "mask": batch["mask"][:, 0]}
        # keep labels only: TerraTorch forwards every other batch entry to the model as a keyword
        if self.task in ("detection", "instance"):
            return self.detection(batch, img)
        out = {k: v for k, v in batch.items() if k in ("mask", "label")}
        if not self.train:
            return {**out, "image": img}
        if self.task in ("segmentation", "regression"):
            mask = batch["mask"]
            h, w, c = img.shape[-2], img.shape[-1], self.crop
            imgs, masks = [], []
            for i in range(img.shape[0]):
                top = int(torch.randint(0, h - c + 1, (1,))) if h > c else 0
                left = int(torch.randint(0, w - c + 1, (1,))) if w > c else 0
                im, mk = img[i, ..., top:top + c, left:left + c], mask[i, ..., top:top + c, left:left + c]
                if torch.rand(1) < 0.5:
                    im, mk = im.flip(-1), mk.flip(-1)
                if torch.rand(1) < 0.5:
                    im, mk = im.flip(-2), mk.flip(-2)
                imgs.append(im)
                masks.append(mk)
            return {**out, "image": torch.stack(imgs), "mask": torch.stack(masks)}
        flip_h = torch.rand(img.shape[0], device=img.device) < 0.5
        flip_v = torch.rand(img.shape[0], device=img.device) < 0.5
        img = torch.where(flip_h.view(-1, *[1] * (img.ndim - 1)), img.flip(-1), img)
        img = torch.where(flip_v.view(-1, *[1] * (img.ndim - 1)), img.flip(-2), img)
        return {**out, "image": img}


def _flip_detection(img, boxes, masks, flip_h: bool, flip_v: bool):
    h, w = img.shape[-2:]
    if flip_h:
        img = img.flip(-1)
        boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], dim=1)
        masks = masks.flip(-1) if masks is not None else None
    if flip_v:
        img = img.flip(-2)
        boxes = torch.stack([boxes[:, 0], h - boxes[:, 3], boxes[:, 2], h - boxes[:, 1]], dim=1)
        masks = masks.flip(-2) if masks is not None else None
    return img, boxes, masks


def _prepare_detection(self, batch: dict, img: torch.Tensor) -> dict:
    """Detection batches keep per-image lists of boxes (xyxy), labels and optional masks."""
    out = {k: batch[k] for k in ("bbox_xyxy", "label", "mask") if k in batch}
    if not self.train:
        return {**out, "image": img}
    imgs, boxes, masks = [], [], []
    for i in range(img.shape[0]):
        m = batch["mask"][i] if "mask" in batch else None
        im, bx, m = _flip_detection(img[i], batch["bbox_xyxy"][i].float(), m,
                                    bool(torch.rand(1) < 0.5), bool(torch.rand(1) < 0.5))
        imgs.append(im)
        boxes.append(bx)
        masks.append(m)
    out["bbox_xyxy"] = boxes
    if "mask" in batch:
        out["mask"] = masks
    return {**out, "image": torch.stack(imgs)}


Prepare.detection = _prepare_detection


class _IgnoreUnknown(dict):
    """Class-name lookup that maps names missing from the class list to the ignore label (-1).

    EverWatch contains boxes whose species is NaN, which crashes the upstream loader; the
    detection task drops boxes labelled -1.
    """

    def __missing__(self, key):
        return -1


def _patched(cls):
    class Patched(cls):
        def setup(self, stage=None):
            super().setup(stage)
            for name in ("train_dataset", "val_dataset", "test_dataset"):
                ds = getattr(self, name, None)
                if ds is not None and isinstance(getattr(ds, "class2idx", None), dict):
                    ds.class2idx = _IgnoreUnknown(ds.class2idx)

    Patched.__name__ = cls.__name__
    return Patched


def build_datamodule(spec: DatasetSpec, root: str, which: str, batch_size: int,
                     num_workers: int = 2, crop: int = 224, standardise: bool = True):
    import geobench_v2.datamodules as dms

    stats = load_stats(spec.name, which) if standardise else None
    if standardise and stats is None:
        raise FileNotFoundError(
            f"no band statistics for {spec.name}/{which}; run: python -m gb2.stats --dataset {spec.name}")
    return _patched(getattr(dms, spec.datamodule))(
        root=f"{root}/{spec.name}", img_size=spec.img_size, band_order=dm_band_order(spec, which),
        batch_size=batch_size, eval_batch_size=batch_size, num_workers=num_workers,
        train_augmentations=Prepare(spec, which, True, crop, stats),
        eval_augmentations=Prepare(spec, which, False, crop, stats),
        pin_memory=True, **spec.dm_kwargs,
    )
