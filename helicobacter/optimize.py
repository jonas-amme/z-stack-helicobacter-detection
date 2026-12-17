"""Tunes the image-level NMS threshold and the detection threshold on a validation set.

Inference runs **once** with the image-level NMS disabled (``COLLECT_NMS_THRESH = 1.0`` is a
no-op) and a low score floor (``det_min``), so the cached detections are post-per-patch-NMS but
pre-image-NMS. The image-level NMS threshold is then swept offline; for each value the
detection threshold that maximises the pooled F1 is found. The best pair is written back to
the model's YAML config (``nms_thresh``, ``det_thresh``), where ``evaluate.py`` picks it up.

Works for every detector: the image-level NMS is part of the inference pipeline, so it also
tunes RT-DETR, which has no per-patch NMS. The per-patch NMS stays at its trained default.
"""
import logging
import pickle
import pprint
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .dataset import read_json_data
from .factory import ConfigCreator
from .inference import (
    PatchInference,
    Predictions,
    default_mode,
    default_z_range,
    load_model_from_config,
    nms_per_class,
    predict_images,
)
from .metrics import optimize_threshold

# Score floor used during collection (== model score_thresh) and lower bound of the
# det_thresh sweep. Must be low enough to retain low-confidence candidates.
DET_MIN = 0.05

# Image-level NMS sweep: (min, max, step), inclusive.
IMAGE_NMS_GRID = (0.1, 0.85, 0.05)

# Image-level NMS threshold while collecting predictions: 1.0 is a true no-op (no box has
# IoU > 1.0), so the cache keeps every per-patch survivor for the sweep.
COLLECT_NMS_THRESH = 1.0


def build_grid(spec: Tuple[float, float, float]) -> np.ndarray:
    """Inclusive ``[min, max]`` grid with the given step, rounded to avoid floating-point drift."""
    lo, hi, step = spec
    return np.round(np.arange(lo, hi + step / 2, step), decimals=4)


def collect_predictions(
    config_file: str | Path,
    dataset: pd.DataFrame,
    img_dir: str | Path,
    mode: str = None,
    z_range: Tuple[int, int] = None,
    default_frame: int = 16,
    det_min: float = DET_MIN,
    batch_size: int = 8,
    num_workers: int = 0,
    overlap: float = 0.3,
    device: str = 'cuda',
    logger: logging.Logger = None,
) -> Dict[str, Predictions]:
    """Runs inference once with the image-level NMS disabled.

    Returns:
        ``file_name -> {boxes, scores, labels}`` (numpy, image coordinates).
    """
    model, config = load_model_from_config(config_file, det_thresh=det_min)
    mode = mode or default_mode(config)
    z_range = tuple(z_range) if z_range else default_z_range(config, default_frame, mode)

    print('Loaded model configurations:')
    pprint.pprint(config)
    print()

    processor = PatchInference(
        model, mode=mode, z_range=z_range, batch_size=batch_size, num_workers=num_workers,
        nms_thresh=COLLECT_NMS_THRESH, device=device, logger=logger,
    )
    return predict_images(processor, dataset, img_dir, config.patch_size, overlap, desc='Collecting predictions')


def apply_image_nms(preds: Dict[str, Predictions], image_nms: float) -> Dict[str, Predictions]:
    """Applies the per-class image-level NMS to each image's pre-NMS predictions."""
    out = {}
    for f, p in preds.items():
        boxes = np.asarray(p['boxes'], dtype=float)
        scores = np.asarray(p['scores'], dtype=float)
        labels = np.asarray(p['labels'])
        if boxes.shape[0] == 0:
            out[f] = {'boxes': np.empty((0, 4)), 'scores': np.empty(0), 'labels': np.empty(0)}
            continue
        b, s, l = nms_per_class(
            torch.as_tensor(boxes, dtype=torch.float),
            torch.as_tensor(scores, dtype=torch.float),
            torch.as_tensor(labels, dtype=torch.long),
            float(image_nms),
        )
        out[f] = {'boxes': b.numpy(), 'scores': s.numpy(), 'labels': l.numpy()}
    return out


def sweep_image_nms(
    dataset: pd.DataFrame,
    preds: Dict[str, Predictions],
    image_grid: np.ndarray,
    det_min: float,
) -> Tuple[Tuple[float, float, float], List[Tuple[float, float, float]]]:
    """Sweeps the image-level NMS threshold; for each value, optimises the detection threshold.

    Returns:
        ``(best, results)``: ``best = (image_nms, det_thresh, f1)``; ``results`` lists all evaluated triples.
    """
    results: List[Tuple[float, float, float]] = []
    best = None

    for image_nms in tqdm(image_grid, desc="image_nms sweep"):
        nms_preds = apply_image_nms(preds, float(image_nms))
        det_thresh, f1, _, _ = optimize_threshold(dataset, nms_preds, min_thresh=det_min)
        row = (float(image_nms), float(det_thresh), float(f1))
        results.append(row)
        if best is None or f1 > best[2]:
            best = row

    return best, results


def optimize_nms(
    config_file: str | Path,
    dataset: str | Path | pd.DataFrame,
    img_dir: str | Path,
    mode: str = None,
    z_range: Tuple[int, int] = None,
    default_frame: int = 16,
    det_min: float = DET_MIN,
    image_nms_grid: Tuple[float, float, float] = IMAGE_NMS_GRID,
    batch_size: int = 8,
    num_workers: int = 0,
    overlap: float = 0.3,
    device: str = 'cuda',
    overwrite: bool = False,
    preds_file: str | Path = None,
    output_file: str | Path = None,
    box_format: str = 'xyxy',
    logger: logging.Logger = None,
) -> Tuple[float, float, float]:
    """Optimises ``nms_thresh`` and ``det_thresh`` on ``dataset`` and writes them to the config.

    Args:
        config_file: Model YAML; updated in place unless ``output_file`` is given.
        dataset: Validation annotation JSON (or its ``read_json_data`` DataFrame).
        img_dir: Folder with the ROI OME-TIFFs and ``manifest.csv``.
        mode, z_range: Inference mode and plane window; default to the model's own (see ``inference.py``).
        preds_file: Optional pickle to cache the pre-image-NMS predictions; reused if it exists
            (unless ``overwrite``).

    Returns:
        ``(image_nms, det_thresh, f1)`` of the best setting.
    """
    if not Path(config_file).exists():
        raise FileNotFoundError(f"Could not find this config_file: {config_file}. Provide existing config_file.")

    if not isinstance(dataset, pd.DataFrame):
        if not Path(dataset).exists():
            raise FileNotFoundError(f"Could not find dataset: {dataset}")
        dataset = read_json_data(dataset, box_format)

    if preds_file is not None and Path(preds_file).exists() and not overwrite:
        print(f"Loading cached predictions from: {preds_file}")
        with open(preds_file, 'rb') as f:
            preds = pickle.load(f)
    else:
        if not Path(img_dir).is_dir():
            raise ValueError(f"This is not a directory: {str(img_dir)}")

        preds = collect_predictions(
            config_file=config_file, dataset=dataset, img_dir=img_dir, mode=mode, z_range=z_range,
            default_frame=default_frame, det_min=det_min, batch_size=batch_size, num_workers=num_workers,
            overlap=overlap, device=device, logger=logger,
        )

        if preds_file is not None:
            preds_file = Path(preds_file)
            preds_file.parent.mkdir(parents=True, exist_ok=True)
            with open(preds_file, 'wb') as f:
                pickle.dump(preds, f)
            print(f"Saved prediction cache at: {preds_file}")

    image_grid = build_grid(tuple(image_nms_grid))
    print(f"\nSweeping image_nms={list(image_grid)}")
    print(f"         det_thresh in [{det_min}, 0.99)\n")

    best, results = sweep_image_nms(dataset, preds, image_grid, det_min)
    best_image, best_det, best_f1 = best

    print("\nBest det_thresh / F1 per image_nms:")
    for image_nms, det_thresh, f1 in results:
        print(f"  image_nms={image_nms:.2f}  det_thresh={det_thresh:.3f}  F1={f1:.4f}")
    print(f"\nBest: F1={best_f1:.4f}  image_nms={best_image:.2f}  det_thresh={best_det:.3f}\n")

    config = ConfigCreator.load(config_file)
    updates = {
        'nms_thresh': float(np.round(best_image, 4)),
        'det_thresh': float(np.round(best_det, 4)),
    }
    config.update(updates)
    print(f"Updated model configs with: {updates}")

    save_to = output_file or config_file
    config.save(save_to)
    print(f"{'Saved new' if output_file else 'Updated'} config file at: {save_to}.")
    return best
