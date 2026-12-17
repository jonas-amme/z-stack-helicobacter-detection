"""Patch-based inference over the annotated areas of (virtual) slides.

Each image is covered by a sliding window of ``PatchConfig.size`` patches (with overlap) inside
its annotated areas. The patch predictions are shifted to image coordinates and merged with a
per-class NMS (the *image-level* NMS, ``nms_thresh``).

Two modes:

* ``3d`` -- one forward pass per patch over the planes ``z_range = (start, end)``; for z-stack
  detectors, ``end - start`` must equal ``num_z_slices`` of the model.
* ``2d`` -- single-plane detectors are applied to every plane in ``z_range`` separately; the
  detections of each plane are NMS-ed, then merged across planes and NMS-ed again.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.ops.boxes import nms as torch_nms
from tqdm.auto import tqdm

from .factory import ConfigCreator, ModelConfig, ModelFactory, Z_STACK_DETECTORS
from .roi_store import open_scene

Coords = Tuple[int, int]
Predictions = Dict[str, np.ndarray]    # 'boxes' [N, 4] xyxy, 'scores' [N], 'labels' [N]

MODES = ('2d', '3d')


@dataclass
class PatchConfig:
    """Patch extraction parameters.

    Attributes:
        size: Side length of the (square) patches.
        overlap: Overlap between adjacent patches (0-1).
        annotated_area: Rectangles ``[xmin, ymin, xmax, ymax]`` of the image that are processed.
    """
    size: int = 1024
    overlap: float = 0.3
    annotated_area: list = None


def default_mode(config: ModelConfig) -> str:
    """``3d`` for z-stack detectors, ``2d`` for the single-plane baseline."""
    return '3d' if config.detector in Z_STACK_DETECTORS else '2d'


def default_z_range(config: ModelConfig, default_frame: int, mode: str) -> Tuple[int, int]:
    """Plane window used when ``--z_range`` is not given.

    ``3d``: the ``num_z_slices`` planes centred on ``default_frame`` (the window the model was
    trained on). ``2d``: only ``default_frame``.
    """
    if mode == '3d':
        if config.detector not in Z_STACK_DETECTORS:
            raise ValueError(f"Mode '3d' needs a z-stack detector, got {config.detector}. Use --mode 2d.")
        start = default_frame - config.num_z_slices // 2
        return start, start + config.num_z_slices
    return default_frame, default_frame + 1


class PatchDataset(Dataset):
    """Sliding-window patches of one image; yields ``([3*Z, H, W] tensor, x, y)``."""

    def __init__(self, image_path: str | Path, patch_config: PatchConfig, z_range: Tuple[int, int]) -> None:
        self.config = patch_config
        self.z_range = tuple(z_range)
        self.scene = open_scene(image_path)
        self.coords = self._get_coords()

    def _get_coords(self) -> List[Coords]:
        """Window positions inside every annotated area; the last row/column is shifted to end at the border."""
        coords = []
        size = self.config.size
        stride = int(size * (1 - self.config.overlap))
        for (xmin, ymin, xmax, ymax) in self.config.annotated_area:
            x_positions = list(range(xmin, xmax - size + 1, stride))
            if x_positions and x_positions[-1] + size < xmax:
                x_positions.append(xmax - size)

            y_positions = list(range(ymin, ymax - size + 1, stride))
            if y_positions and y_positions[-1] + size < ymax:
                y_positions.append(ymax - size)

            for y in y_positions:
                for x in x_positions:
                    coords.append((x, y))
        return coords

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        x, y = self.coords[idx]
        size = self.config.size
        patch = self.scene.read_block(rect=(x, y, size, size), slices=self.z_range)   # [Z, H, W, 3]
        slices = [torch.from_numpy(sl / 255.).permute(2, 0, 1).type(torch.float32) for sl in patch]
        return torch.cat(slices, dim=0), x, y

    @staticmethod
    def collate_fn(batch):
        patches, x_coords, y_coords = zip(*batch)
        return list(patches), list(x_coords), list(y_coords)


def nms_per_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    nms_thresh: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-maximum suppression applied independently per class.

    Returns the concatenated (boxes, scores, labels) that survive. An empty input yields
    empty tensors of matching shape.
    """
    if labels.numel() == 0:
        return torch.empty((0, 4)), torch.empty(0), torch.empty(0)

    final_boxes, final_scores, final_labels = [], [], []
    for label in labels.unique():
        mask = labels == label
        class_boxes = boxes[mask]
        class_scores = scores[mask]

        keep = torch_nms(class_boxes, class_scores, nms_thresh)

        final_boxes.append(class_boxes[keep])
        final_scores.append(class_scores[keep])
        final_labels.append(labels[mask][keep])

    return torch.cat(final_boxes), torch.cat(final_scores), torch.cat(final_labels)


class PatchInference:
    """Runs a detector over the annotated areas of an image and merges the patch predictions.

    Args:
        model: Detector taking a list of ``[3*Z, H, W]`` tensors (``BaseDetectionModule`` or raw model).
        mode: ``2d`` or ``3d`` (see module docstring).
        z_range: Planes ``(start, end)`` (end exclusive) to run on.
        batch_size: Patches per forward pass.
        num_workers: DataLoader workers for patch reading.
        nms_thresh: Image-level NMS IoU threshold (1.0 disables it).
        device: ``cuda`` or ``cpu``; falls back to CPU if CUDA is unavailable.
    """

    def __init__(
        self,
        model: nn.Module,
        mode: str,
        z_range: Tuple[int, int],
        batch_size: int = 8,
        num_workers: int = 0,
        nms_thresh: float = 0.3,
        device: str = 'cuda',
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.model = model
        self.mode = mode
        self.z_range = tuple(z_range)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.nms_thresh = nms_thresh
        self.logger = logger or logging.getLogger(__name__)

        if device == 'cuda' and not torch.cuda.is_available():
            self.logger.warning("CUDA requested but not available. Using CPU instead.")
            device = 'cpu'
        self.device = torch.device(device)

        self.model.eval()
        self.model.to(self.device)

    def _dataloader(self, image_path: str | Path, patch_config: PatchConfig, z_range: Tuple[int, int]) -> DataLoader:
        dataset = PatchDataset(image_path, patch_config, z_range)
        return DataLoader(dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                          collate_fn=dataset.collate_fn)

    @torch.no_grad()
    def _predict_patches(self, dataloader: DataLoader) -> Dict[str, torch.Tensor]:
        """Forward pass over all patches; boxes are shifted to image coordinates and merged by NMS."""
        boxes_list, scores_list, labels_list = [], [], []
        for batch, batch_x, batch_y in dataloader:
            predictions = self.model([img.to(self.device) for img in batch])
            for pred, x, y in zip(predictions, batch_x, batch_y):
                if len(pred['boxes']) > 0:
                    offset = torch.tensor([x, y, x, y], device=pred['boxes'].device)
                    boxes_list.append((pred['boxes'] + offset).cpu())
                    scores_list.append(pred['scores'].cpu())
                    labels_list.append(pred['labels'].cpu())

        if not boxes_list:
            return {'boxes': torch.empty((0, 4)), 'scores': torch.empty(0), 'labels': torch.empty(0)}

        boxes, scores, labels = nms_per_class(
            torch.cat(boxes_list), torch.cat(scores_list), torch.cat(labels_list), self.nms_thresh)
        return {'boxes': boxes, 'scores': scores, 'labels': labels}

    def process_image(self, image_path: str | Path, patch_config: PatchConfig) -> Predictions:
        """Detections of one image in image coordinates, as numpy arrays."""
        if self.mode == '3d':
            result = self._predict_patches(self._dataloader(image_path, patch_config, self.z_range))
            boxes, scores, labels = result['boxes'], result['scores'], result['labels']
        else:
            per_plane = []
            for z in tqdm(range(*self.z_range), desc='Processing z-levels', leave=False):
                per_plane.append(self._predict_patches(self._dataloader(image_path, patch_config, (z, z + 1))))
            boxes, scores, labels = nms_per_class(
                torch.cat([p['boxes'] for p in per_plane]),
                torch.cat([p['scores'] for p in per_plane]),
                torch.cat([p['labels'] for p in per_plane]),
                self.nms_thresh,
            )
        return {'boxes': boxes.numpy(), 'scores': scores.numpy(), 'labels': labels.numpy()}


def load_model_from_config(config_file: str | Path, det_thresh: float = None):
    """Loads ``(model, config)`` from a YAML config (see ``factory.py``)."""
    config = ConfigCreator.load(config_file)
    model = ModelFactory.load(config, det_thresh)
    return model, config


def predict_images(
    processor: PatchInference,
    dataset: pd.DataFrame,
    img_dir: str | Path,
    patch_size: int,
    overlap: float,
    desc: str = 'Running inference',
) -> Dict[str, Predictions]:
    """Runs ``processor`` on every image of an annotation DataFrame (``read_json_data`` output).

    Returns:
        ``file_name -> {boxes, scores, labels}`` in the frame of the annotations.
    """
    img_dir = Path(img_dir)
    unique_images = dataset.groupby('image_id').first().reset_index()

    preds = {}
    for _, row in tqdm(unique_images.iterrows(), desc=desc, total=len(unique_images)):
        file_name = row['file_name']
        patch_config = PatchConfig(size=patch_size, overlap=overlap, annotated_area=row['annotated_area'])
        preds[file_name] = processor.process_image(img_dir.joinpath(file_name), patch_config)
    return preds
