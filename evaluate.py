"""Evaluate a trained model on an annotation set (F1, precision, recall, AP@0.5, FROC, case-level metrics).

The model, its image-level NMS threshold and its detection threshold come from the YAML written by
``train.py`` / ``optimize_nms.py``. The metrics are printed and written to ``--output_file``
(default: the YAML path with a ``.json`` suffix). Predictions can be saved with ``--preds_file``
and re-scored without a GPU with ``--load_preds_file``.

Example:
    python evaluate.py --config_file models/a4_0/ZStackFCOS_a4_0.yaml \\
        --dataset_file <data>/annotations/test.json --img_dir <data>
"""
import argparse
import pickle
import pprint
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from helicobacter.dataset import read_json_data
from helicobacter.factory import ConfigCreator
from helicobacter.inference import (
    PatchInference, default_mode, default_z_range, load_model_from_config, predict_images)
from helicobacter.metrics import HelicobacterEvaluation
from helicobacter.optimize import DET_MIN


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_file",    type=str, required=True, help="Model YAML written by train.py.")
    parser.add_argument("--dataset_file",   type=str, required=True, help="Annotation JSON to evaluate on (e.g. test.json).")
    parser.add_argument("--img_dir",        type=str, default=None, help="Folder with the ROI OME-TIFFs and manifest.csv (not needed with --load_preds_file).")
    parser.add_argument("--mode",           type=str, default=None, choices=['2d', '3d'], help="3d: one pass over the z-window (z-stack models). 2d: single-plane model on every plane of --z_range, then merged. Default: by model.")
    parser.add_argument("--z_range",        nargs=2, type=int, default=None, metavar=("START", "END"), help="Planes START..END-1. Default: the model's own window centred on --default_frame (single plane for 2d).")
    parser.add_argument("--default_frame",  type=int, default=16, help="Centre plane for the default --z_range.")
    parser.add_argument("--nms_thresh",     type=float, default=None, help="Image-level NMS threshold. Default: nms_thresh of the config (set by optimize_nms.py).")
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--device",         type=str, default='cuda')
    parser.add_argument("--num_workers",    type=int, default=0)
    parser.add_argument("--overlap",        type=float, default=0.3, help="Overlap between patches.")
    parser.add_argument("--box_format",     type=str, default='xyxy')
    parser.add_argument("--output_file",    type=str, default=None, help="Where to write the metrics JSON. Default: next to the config.")
    parser.add_argument("--preds_file",     type=str, default=None, help="Save the predictions (.pkl) after inference.")
    parser.add_argument("--load_preds_file", type=str, default=None, help="Score these saved predictions instead of running the model (unless --overwrite).")
    parser.add_argument("--overwrite",      action="store_true", help="Run inference even if --load_preds_file exists.")
    return parser.parse_args()


def evaluate(
    config_file: str,
    dataset_file: str,
    img_dir: Optional[str] = None,
    mode: Optional[str] = None,
    z_range: Optional[Tuple[int, int]] = None,
    default_frame: int = 16,
    nms_thresh: Optional[float] = None,
    batch_size: int = 8,
    device: str = 'cuda',
    num_workers: int = 0,
    overlap: float = 0.3,
    box_format: str = 'xyxy',
    output_file: Optional[str] = None,
    preds_file: Optional[str] = None,
    load_preds_file: Optional[str] = None,
    overwrite: bool = False,
    logger: logging.Logger = None,
) -> Dict:
    """Runs (or loads) the predictions, scores them and returns the aggregate metrics."""
    if not Path(config_file).exists():
        raise FileNotFoundError(f"Could not find this config_file: {config_file}. Provide existing config_file.")
    if not Path(dataset_file).exists():
        raise FileNotFoundError(f"Could not find dataset: {dataset_file}")
    dataset = read_json_data(dataset_file, box_format)

    use_cached_preds = load_preds_file is not None and Path(load_preds_file).exists() and not overwrite

    if use_cached_preds:
        print(f"Loading cached predictions from: {load_preds_file}")
        with open(load_preds_file, 'rb') as file:
            preds = pickle.load(file)
        config = ConfigCreator.load(config_file)
    else:
        if img_dir is None or not Path(img_dir).is_dir():
            raise ValueError(f"--img_dir must be an existing directory, got: {img_dir}")

        # Predictions are collected down to the score floor; the config's det_thresh is applied
        # in the metrics (AP uses all of them).
        model, config = load_model_from_config(config_file, det_thresh=DET_MIN)
        mode = mode or default_mode(config)
        z_range = tuple(z_range) if z_range else default_z_range(config, default_frame, mode)
        processor = PatchInference(
            model, mode=mode, z_range=z_range, batch_size=batch_size, num_workers=num_workers,
            nms_thresh=config.nms_thresh if nms_thresh is None else nms_thresh, device=device, logger=logger)
        preds = predict_images(processor, dataset, img_dir, config.patch_size, overlap)

    print('Loaded model configurations:')
    pprint.pprint(config)
    print()

    output_file = Path(output_file) if output_file is not None else Path(config_file).with_suffix('.json')
    output_file.parent.mkdir(parents=True, exist_ok=True)

    evaluation = HelicobacterEvaluation(
        json_file=dataset,
        preds=preds,
        output_file=output_file,
        det_thresh=config.det_thresh,
        box_format=box_format,
    )
    evaluation.evaluate()
    print('Evaluation done.')
    pprint.pprint(evaluation._metrics['aggregates'])

    if preds_file is not None and not use_cached_preds:
        preds_file = Path(preds_file)
        preds_file.parent.mkdir(parents=True, exist_ok=True)
        with open(preds_file, 'wb') as file:
            pickle.dump(preds, file)

    return evaluation._metrics['aggregates']


if __name__ == "__main__":
    evaluate(**vars(get_args()))
    print('End of script.')
