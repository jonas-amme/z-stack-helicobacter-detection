# Helicobacter detection in H&E z-stacks

Training, evaluation and inference code for detecting *Helicobacter* spp. in H&E-stained whole-slide
z-stacks. It works with the published dataset (cropped annotated regions, 27 focal planes each, as
OME-TIFF) and with the models trained on it.

| Detector (`--model`) | Input | Description |
|---|---|---|
| `ZStackFCOS` | `Z` planes | FCOS with per-plane ResNet features fused per FPN level (`--fusion_type spatial_channel`, `channel`, `spatial`, `cross_attention`), or an early 3D-conv stem (`--backbone_type 3d_stem`). Heads `standard`, `soft`, `qfl`; label assignment `standard`, `atss`, `simota`. |
| `ZStackRTDETR` | `Z` planes | RT-DETR (hybrid encoder, IoU-aware query selection, deformable decoder) on the same z-stack backbone. |
| `FCOS` | 1 plane | Stock torchvision FCOS, the single-plane 2D baseline. |

`distill.py` trains a single-plane student against a frozen z-stack teacher (cross-plane distillation).

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/). Python ≥ 3.10 (`.python-version` pins 3.12);
tested with Python 3.12, torch 2.7, torchvision 0.22, lightning 2.5, numpy 2.2. `uv.lock` pins the
exact versions of all dependencies; torch/torchvision come from the CUDA 12.6 wheel index
(`[tool.uv.sources]` in `pyproject.toml`), which runs on any CUDA 12.x driver ≥ 525. For a CPU-only or
other CUDA build, change the index there.

```bash
uv sync                  # creates .venv and installs the locked dependencies (incl. pytest)
uv sync --extra wandb    # optional: --logger wandb
uv sync --no-dev         # without pytest
```

Run the scripts inside the environment with `uv run`, e.g. `uv run python train.py --help`
(the commands below are written as `python ...`; prefix them with `uv run` or activate `.venv`).

## Data

Download the dataset and extract the three image archives (`images_train.zip`, `images_val.zip`,
`images_test.zip`) into **one folder next to `manifest.csv`**. This folder is `--img_dir`:

```
<data>/manifest.csv
<data>/slide_001_roi00.ome.tif  ...         # 240 ROI z-stacks, (27, H, W, 3) uint8
```

The annotation files (`train.json`, `val.json`, `test.json`, `train_quantile.json`, `train_minmax.json`) can
be kept anywhere; they refer to the ROIs by file name. Boxes are `xyxy` in ROI pixel coordinates.

Internally the ROIs of one slide are placed back at their original offsets (from `manifest.csv`), so
patch sampling, per-slide metrics and the image-level NMS work on the *slide* as in the original
experiments; reads never leave the stored ROIs.

> **Note on the data format.** We publish only the annotated ROIs as OME-TIFF, not the whole-slide
> images in their native `.vsi` format: the whole-slide z-stacks are extremely large and the memory
> requirements make distributing them impractical. The experiments can still be reproduced with this
> codebase and the OME-TIFF files. Whole-slide `.vsi` files are not needed or supported.

## Evaluate a trained model

A model is a YAML file (written by `train.py`) next to its checkpoint. `evaluate.py` takes the image-level
NMS threshold and the detection threshold from the YAML. The YAML's `checkpoint:` entry is resolved as
given, relative to the YAML, or as a file name next to the YAML, so a folder holding the `.yaml` and the
`.ckpt` is self-contained. Weights are loaded **strictly**: a checkpoint that does not fit the architecture
is rejected with a list of the offending keys instead of silently running with randomly initialised layers.

```bash
python evaluate.py --config_file models/a4_0/ZStackFCOS_a4_0.yaml \
    --dataset_file <data>/test.json --img_dir <data>
```

Without `--z_range` a z-stack model reads the `num_z_slices` planes centred on `--default_frame` (16), the
window it was trained on (`--z_range 13 20` is planes 13-19 for a 7-plane model; the end is exclusive).
Metrics (F1, precision, recall, AP@0.5, FROC-AUC, case-level metrics) are printed and written to
`--output_file` (default: the YAML path with `.json`).

```bash
# 2D baseline on one plane (default), or on every plane of a window with the detections merged
python evaluate.py --config_file models/b1_c_0/FCOS_b1_c_0.yaml --dataset_file <data>/test.json --img_dir <data>
python evaluate.py --config_file models/b1_c_0/FCOS_b1_c_0.yaml --dataset_file <data>/test.json --img_dir <data> \
    --mode 2d --z_range 13 20
```

`inference.py` saves the raw predictions (`{file_name: {boxes, scores, labels}}`, boxes in the slide frame)
instead of scoring them; `evaluate.py --load_preds_file preds.pkl` re-scores saved predictions without a GPU.

`export_model.py` turns a finished run into such a folder: weights only (no optimizer state) and a relative
checkpoint path.

```bash
python export_model.py --config_file experiments/a4_0/ZStackFCOS_a4_0.yaml --out_dir models/a4_0
```

## Training

```bash
python train.py --model ZStackFCOS --run_name a4_0 --img_dir <data> \
    --train_dataset_file <data>/train.json --val_dataset_file <data>/val.json \
    --backbone resnet18 --weights IMAGENET1K_V1 --patch_size 512 --returned_layers 1 2 \
    --z_slice_count 7 --backbone_type attention_fusion --fusion_type cross_attention --head_type standard \
    --sample_slides continuous --sample_coords continuous \
    --batch_size 4 --grad_accum_batches 4 --early_stopping
```

This is the recipe of the `a4` models. `a7` (RT-DETR) is the same with `--model ZStackRTDETR`; the 2D
baseline `b1_c` is `--model FCOS --sample_slices range` (a random plane of 13-19 per patch) with the same
backbone, patch and sampling settings. Pseudo-label runs use `train_quantile.json` / `train_minmax.json` as
`--train_dataset_file`, with `--use_soft_labels` and `--head_type soft`; SimOTA assignment is `--matcher simota`.

A run writes `<exp_dir>/<run_name>/{<run_name>.ckpt, <Model>_<run_name>.yaml, logs/, metrics/}` (metrics as
CSV; `--logger wandb --entity <user>` logs to Weights & Biases instead). Afterwards `optimize_nms` tunes
the image-level NMS threshold and the detection threshold on the validation set and stores them in the YAML:
inference runs once with the image-level NMS disabled, then both thresholds are swept offline for the best
pooled F1. It also works stand-alone:

```bash
python optimize_nms.py --config_file models/a4_0/ZStackFCOS_a4_0.yaml --dataset <data>/val.json --img_dir <data>
```

Every other flag has `--help`. The patch sampling draws new patches every epoch
(`--reload_epochs 1`); with `--sample_slides continuous --sample_coords continuous` each epoch covers all
annotated regions with 30 % patch overlap and `--num_train_samples` is ignored.

### Distillation

```bash
python distill.py --teacher_config models/a4_0/ZStackFCOS_a4_0.yaml --run_name a4_0_distilled \
    --img_dir <data> --train_dataset_file <data>/train.json --val_dataset_file <data>/val.json \
    --w_feat 1.0 --fg_weight 5.0 --init_from_teacher

# the student reads one plane, so the default z-window has width 1
python evaluate.py --config_file experiments/a4_0_distilled/ZStackFCOS_a4_0_distilled.yaml \
    --dataset_file <data>/test.json --img_dir <data>
```

## Layout

```
train.py  distill.py  evaluate.py  inference.py  optimize_nms.py  export_model.py
helicobacter/
  roi_store.py        reader of the OME-TIFF ROI stacks / virtual slides
  roi_annotations.py  ROI-format JSON -> slide-frame annotations
  dataset.py          2D and z-stack training datasets
  datamodule.py       Lightning data modules and augmentations
  inference.py        sliding-window inference, image-level NMS
  metrics.py          F1 / AP / FROC / case-level metrics, threshold sweep
  optimize.py         image-NMS + detection-threshold tuning
  factory.py          YAML configs, model construction and (strict) loading
  litmodel.py         Lightning training wrapper (monitors val/map)
  distill.py          distillation module
  models/             zstack_fcos.py, rtdetr.py, common.py (2D FCOS, backbones)
tests/                pytest suite on a small synthetic ROI store (no data, no GPU needed)
```

## Tests

```bash
uv run pytest
```

## Notes

* `evaluate.py` writes its metrics next to the model YAML by default; use `--output_file` to keep an
  existing metrics file.
* Labels are not species-specific (class `Hspp`); see the dataset README.
