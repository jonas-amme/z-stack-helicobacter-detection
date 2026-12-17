"""Training datasets over the published ROI z-stack store.

Annotation JSONs are read into a flat ``pandas.DataFrame`` (one row per box). The published
JSONs are in ROI format and are regrouped into slide frame on reading (see
``roi_annotations.py``), so every "slide" is a virtual slide made of its ROI crops and
patches are sampled within the annotated rectangles only.

* ``DetectionDataset``       -- 2D patches: one plane per sample (the 2D FCOS baseline).
* ``ZStackDetectionDataset`` -- z-stack patches ``[3*Z, H, W]``: ``Z`` consecutive planes
  concatenated along the channel dimension.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import torch
from numpy.random import choice, randint
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from .roi_annotations import is_roi_json, roi_to_slide_json
from .roi_store import open_scene

Coords = Tuple[int, int]

ANNOTATION_COLUMNS = ['file_name', 'category_id', 'xmin', 'ymin', 'xmax', 'ymax', 'soft_label']


def read_json_data(json_file: str | Path, box_format: str = 'xyxy', group_rois: bool = True) -> pd.DataFrame:
    """Reads an annotation JSON into a DataFrame with one row per annotation.

    ROI-coordinate JSONs (one image per cropped ROI) are regrouped into slide coordinates
    unless ``group_rois=False``. Images without annotations keep a row with NaN box columns.
    Missing soft labels default to 1.0 (hard ground truth).

    Raises:
        ValueError: If the box format is not ``xyxy`` or ``xywh``.
    """
    with open(json_file, 'r') as f:
        database = json.load(f)
    if group_rois and is_roi_json(database):
        database = roi_to_slide_json(database, box_format)
    image_df = pd.DataFrame.from_dict(database['images']).rename({'id': 'image_id'}, axis=1)
    annotations_df = pd.DataFrame.from_dict(database['annotations'])

    if 'soft_label' not in annotations_df.columns:
        annotations_df['soft_label'] = 1.

    dataset = image_df.merge(annotations_df, how='left', on='image_id')

    has_bbox = dataset['bbox'].notna()
    for col in ['xmin', 'ymin', 'xmax', 'ymax']:
        dataset[col] = np.nan

    if box_format == 'xyxy':
        dataset.loc[has_bbox, ['xmin', 'ymin', 'xmax', 'ymax']] = np.array(dataset.loc[has_bbox, 'bbox'].tolist())
    elif box_format == 'xywh':
        bboxes = np.array(dataset.loc[has_bbox, 'bbox'].tolist())
        dataset.loc[has_bbox, 'xmin'] = bboxes[:, 0]
        dataset.loc[has_bbox, 'ymin'] = bboxes[:, 1]
        dataset.loc[has_bbox, 'xmax'] = bboxes[:, 0] + bboxes[:, 2]
        dataset.loc[has_bbox, 'ymax'] = bboxes[:, 1] + bboxes[:, 3]
    else:
        raise ValueError(f'Unsupported box format: {box_format}')

    # bbox rows without a score default to 1.0
    dataset.loc[has_bbox & dataset['soft_label'].isna(), 'soft_label'] = 1.0
    return dataset


@dataclass
class SlideObject:
    """A (virtual) slide z-stack with its annotations, from which patches are read."""
    slide_path: str | Path
    annotations: pd.DataFrame = field(default=None, repr=False)
    annotated_area: List[List[int]] = field(default=None, repr=False)
    size: int = field(default=1024, repr=False)

    def __post_init__(self):
        self.scene = open_scene(self.slide_path)

    @property
    def num_z_slices(self) -> int:
        return self.scene.num_z_slices

    @property
    def patch_size(self) -> Coords:
        return (self.size, self.size)

    def load_image(self, location: Coords, size: Coords, z_range: Tuple[int, int] = None) -> np.ndarray:
        """Reads a patch of planes ``z_range = (start, end)`` (all planes if None).

        Returns:
            ``(Z, height, width, 3)`` uint8 array.
        """
        if z_range is None:
            start_z, end_z = 0, self.num_z_slices
        else:
            start_z, end_z = z_range
            if start_z < 0 or end_z > self.num_z_slices or start_z >= end_z:
                raise ValueError(f"Invalid z_range {z_range}. Valid range is 0-{self.num_z_slices-1}")
        return self.scene.read_block(rect=[*location, *size], slices=(start_z, end_z))

    def load_labels(self, coords: Coords, label: int = None, delta: int = 25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the annotations fully inside the patch, in patch coordinates.

        Args:
            coords: Top-left patch coordinates in the slide frame.
            label: Only return annotations of this class (all if None).
            delta: Margin (px) a box must keep to the patch border to be included.

        Returns:
            Boxes ``[N, 4]`` (xyxy, patch coordinates), class labels and soft labels.
        """
        annos, labels, soft = self.labels

        if label is not None:
            mask = labels == label
            annos, labels, soft = annos[mask], labels[mask], soft[mask]

        if len(annos) == 0:
            return (np.zeros((0, 4), dtype=np.int64),
                    np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float32))

        x, y = coords
        mask = ((x + delta) < annos[:, 0]) & (annos[:, 2] < (x + self.size - delta)) & \
               ((y + delta) < annos[:, 1]) & (annos[:, 3] < (y + self.size - delta))

        boxes = annos[mask]
        boxes[:, [0, 2]] -= x
        boxes[:, [1, 3]] -= y
        return boxes, labels[mask], soft[mask]

    @property
    def labels(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All annotations in slide coordinates (boxes, labels, soft labels); empty arrays if none."""
        empty = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.float32))
        if self.annotations is None or self.annotations.empty:
            return empty

        # drop rows with NaN coordinates (images without objects)
        valid_annos = self.annotations.dropna(subset=['xmin', 'ymin', 'xmax', 'ymax'])
        if valid_annos.empty:
            return empty

        annos = valid_annos[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy()
        labels = valid_annos['category_id'].to_numpy()
        soft = valid_annos['soft_label'].to_numpy().astype(np.float32) \
            if 'soft_label' in valid_annos.columns else np.ones(len(valid_annos), dtype=np.float32)
        return annos, labels, soft


class DetectionDataset(Dataset):
    """2D patches (one plane per sample) from the z-stacks; pseudo-epochs are re-sampled by ``_create_samples``.

    Args:
        img_dir: Folder with the ROI OME-TIFFs and ``manifest.csv``.
        json_file: Annotation JSON.
        box_format: ``xyxy`` or ``xywh``.
        sample_slides: ``random`` (draw ``num_samples`` slides) or ``continuous`` (all slides).
        sample_slices: Plane choice: ``default`` (``default_frame``), ``random`` (any plane),
            or ``range`` (one of the planes 13-19).
        sample_coords: ``random`` (one random patch per drawn slide) or ``continuous``
            (a sliding window with ``overlap`` over all annotated areas).
        use_soft_labels: Return the soft labels of the JSON instead of 1.0.
        default_frame: Plane used for ``sample_slices='default'``.
        num_samples: Samples per pseudo-epoch (random sampling).
        patch_size: Side length of the square patches.
        overlap: Patch overlap for ``continuous`` coordinates.
        transforms: albumentations pipeline applied to training patches.
    """
    slide_cls = SlideObject

    def __init__(
        self,
        img_dir: str | Path,
        json_file: str | Path,
        box_format: str = 'xyxy',
        sample_slides: str = 'random',
        sample_slices: str = 'default',
        sample_coords: str = 'random',
        use_soft_labels: bool = False,
        default_frame: int = 17,
        num_samples: int = 1024,
        patch_size: int = 1024,
        overlap: float = 0.3,
        transforms: Union[List[Callable], Callable] = None) -> None:

        self.img_dir = Path(img_dir)
        self.json_file = json_file
        self.box_format = box_format
        self.sample_slides = sample_slides
        self.sample_slices = sample_slices
        self.sample_coords = sample_coords
        self.default_frame = default_frame
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.overlap = overlap
        self.transforms = transforms
        self.use_soft_labels = use_soft_labels

        self._init_slide_objects()
        self._create_samples()

    def _init_slide_objects(self) -> None:
        """Opens one ``SlideObject`` per (virtual) slide of the annotation file."""
        dataset = read_json_data(self.json_file, self.box_format)
        fns = dataset['file_name'].unique().tolist()

        slide_objects = {}
        for fn in tqdm(fns, desc='Initializing slide objects'):
            file_subset = dataset.query('file_name == @fn')

            # slides without boxes are kept: they provide negative patches
            annos = file_subset.dropna(subset=['bbox'])[ANNOTATION_COLUMNS]
            rois = file_subset['annotated_area'].drop_duplicates().item()

            slide_objects[fn] = self.slide_cls(
                slide_path=self.img_dir.joinpath(fn),
                annotations=annos,
                annotated_area=rois,
                size=self.patch_size,
            )

        self.slide_objects = slide_objects
        self.filenames = fns
        self.classes = dataset['category_id'].dropna().unique().tolist()
        self.dataset = dataset

    # ------------------------------------------------------------------ sampling
    def _sample_coords_random(self, slide_ids: List[str]) -> Dict[int, Dict[str, str | Coords]]:
        """Samples one random patch position per slide id, uniformly over its annotated areas."""
        samples = dict()
        for sample_id, slide_id in enumerate(slide_ids):
            sl = self.slide_objects[slide_id]
            roi_id = choice(len(sl.annotated_area))
            x1, y1, x2, y2 = sl.annotated_area[roi_id]
            patch_width, patch_height = sl.patch_size

            x = randint(x1, x2 - patch_width)
            y = randint(y1, y2 - patch_height)
            samples[sample_id] = {'file': slide_id, 'coords': (x, y)}
        return samples

    def _sample_coords_continuous(self, slide_ids: List[str]) -> Dict[int, Dict[str, str | Coords]]:
        """Samples all positions of a sliding window with overlap from all annotated areas."""
        samples = dict()
        sample_id = 0
        for slide_id in slide_ids:
            sl = self.slide_objects[slide_id]

            for (xmin, ymin, xmax, ymax) in sl.annotated_area:
                stride = int(self.patch_size * (1 - self.overlap))

                x_positions = list(range(xmin, xmax - self.patch_size + 1, stride))
                if x_positions and x_positions[-1] + self.patch_size < xmax:
                    x_positions.append(xmax - self.patch_size)

                y_positions = list(range(ymin, ymax - self.patch_size + 1, stride))
                if y_positions and y_positions[-1] + self.patch_size < ymax:
                    y_positions.append(ymax - self.patch_size)

                for y in y_positions:
                    for x in x_positions:
                        samples[sample_id] = {'file': slide_id, 'coords': (x, y)}
                        sample_id += 1
        return samples

    def _sample_coords(self, slide_ids: List[str]) -> Dict[int, Dict[str, str | Coords]]:
        if self.sample_coords == 'random':
            return self._sample_coords_random(slide_ids)
        elif self.sample_coords == 'continuous':
            return self._sample_coords_continuous(slide_ids)
        raise ValueError(f'Unsupported coords sampling strategy: {self.sample_coords}.')

    def _sample_slides(self) -> List[str]:
        if self.sample_slides == 'random':
            return choice(list(self.slide_objects.keys()), size=self.num_samples, replace=True).tolist()
        elif self.sample_slides == 'continuous':
            return list(self.slide_objects.keys())
        raise ValueError(f'Unsupported slides sampling strategy: {self.sample_slides}.')

    def _sample_slices(self, slide: SlideObject) -> int:
        if self.sample_slices == 'default':
            return self.default_frame
        elif self.sample_slices == 'random':
            return choice(slide.num_z_slices)
        elif self.sample_slices == 'range':
            return choice([13, 14, 15, 16, 17, 18, 19])
        raise ValueError(f"Unsupported slice sampling: {self.sample_slices}.")

    def _create_samples(self) -> None:
        """Draws the samples of one pseudo-epoch."""
        self.samples = self._sample_coords(self._sample_slides())

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[Tensor, Dict[str, Tensor]]:
        sample = self.samples[idx]
        file, coords = sample['file'], sample['coords']
        slide = self.slide_objects[file]

        frame = self._sample_slices(slide)
        img = slide.load_image(coords, size=(self.patch_size, self.patch_size), z_range=(frame, frame + 1))[0]
        boxes, labels, soft_labels = slide.load_labels(coords)

        if not self.use_soft_labels:
            soft_labels = np.ones(boxes.shape[0], dtype=np.float32)

        if self.transforms is not None and boxes.shape[0] > 0:
            t = self.transforms(image=img, bboxes=boxes,
                                class_labels=labels, soft_labels=soft_labels)
            img = t['image']
            boxes = t['bboxes']
            labels = t['class_labels']
            soft_labels = t['soft_labels']

        if len(boxes) == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
            soft_labels = np.zeros((0,), dtype=np.float32)

        img = torch.from_numpy(np.asarray(img) / 255.).permute(2, 0, 1).type(torch.float32)

        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'soft_labels': torch.as_tensor(soft_labels, dtype=torch.float32),
        }
        return img, target

    @staticmethod
    def collate_fn(batch):
        """Stacks images to ``[B, C, H, W]``; targets stay a list of dicts."""
        images, targets = zip(*batch)
        return torch.stack(images, dim=0), list(targets)


class ZStackDetectionDataset(DetectionDataset):
    """Z-stack patches: ``z_slice_count`` consecutive planes concatenated to ``[3*Z, H, W]``.

    Args (in addition to ``DetectionDataset``):
        sample_slices: ``z_range`` (a window of ``z_slice_count`` planes chosen by
            ``z_sampling_mode``), ``random`` (a random window), or ``default`` (one plane).
        z_slice_count: Number of planes per sample.
        z_sampling_mode: ``centered`` (window centred on ``default_center_slice``) or ``random``.
        default_center_slice: Centre plane of the ``centered`` window.
    """

    def __init__(
        self,
        img_dir: str | Path,
        json_file: str | Path,
        sample_slides: str = 'random',
        sample_coords: str = 'random',
        sample_slices: str = 'z_range',
        z_slice_count: int = 5,
        z_sampling_mode: str = 'centered',
        default_center_slice: int = 17,
        use_soft_labels: bool = False,
        num_samples: int = 1024,
        patch_size: int = 1024,
        transforms: Union[List[Callable], Callable] = None) -> None:

        self.z_slice_count = z_slice_count
        self.z_sampling_mode = z_sampling_mode
        self.default_center_slice = default_center_slice

        super().__init__(
            img_dir=img_dir,
            json_file=json_file,
            sample_slides=sample_slides,
            sample_coords=sample_coords,
            sample_slices=sample_slices,
            default_frame=default_center_slice,
            num_samples=num_samples,
            patch_size=patch_size,
            transforms=transforms,
            use_soft_labels=use_soft_labels,
        )

    def _sample_z_slices(self, slide: SlideObject) -> Tuple[int, int]:
        """Returns the plane window ``(start, end)`` (end exclusive) of one sample."""
        max_z = slide.num_z_slices

        if self.sample_slices == 'default':
            center = self.default_center_slice
            return center, center + 1

        elif self.sample_slices == 'random':
            if max_z <= self.z_slice_count:
                return 0, max_z
            start = randint(0, max_z - self.z_slice_count)
            return start, start + self.z_slice_count

        elif self.sample_slices == 'z_range':
            if self.z_sampling_mode == 'centered':
                center = min(max(self.default_center_slice, 0), max_z - 1)
                half_range = self.z_slice_count // 2
                start = max(0, center - half_range)
                end = min(max_z, start + self.z_slice_count)

                # near the stack border the window is shifted to keep its size
                if end - start < self.z_slice_count:
                    start = max(0, end - self.z_slice_count)
                return start, end

            elif self.z_sampling_mode == 'random':
                if max_z <= self.z_slice_count:
                    return 0, max_z
                start = randint(0, max_z - self.z_slice_count)
                return start, start + self.z_slice_count

            raise ValueError(f"Unsupported z_sampling_mode: {self.z_sampling_mode}")

        raise ValueError(f"Unsupported sample_slices strategy: {self.sample_slices}")

    def __getitem__(self, idx) -> Tuple[Tensor, Dict[str, Tensor]]:
        sample = self.samples[idx]
        file, coords = sample['file'], sample['coords']
        slide = self.slide_objects[file]

        z_start, z_end = self._sample_z_slices(slide)
        z_stack = slide.load_image(coords, size=(self.patch_size, self.patch_size), z_range=(z_start, z_end))
        boxes, labels, soft_labels = slide.load_labels(coords)

        if not self.use_soft_labels:
            soft_labels = np.ones(boxes.shape[0], dtype=np.float32)

        if self.transforms is not None and boxes.shape[0] > 0:
            # the same geometric / colour transform is applied to every plane
            transform_dict = {'image': z_stack[0], 'bboxes': boxes, 'class_labels': labels, 'soft_labels': soft_labels}
            for i in range(1, self.z_slice_count):
                transform_dict[f'image{i}'] = z_stack[i]

            transformed = self.transforms(**transform_dict)

            transformed_slices = [transformed['image']]
            for i in range(1, self.z_slice_count):
                transformed_slices.append(transformed[f'image{i}'])

            boxes = transformed['bboxes']
            labels = transformed['class_labels']
            soft_labels = transformed['soft_labels']

            if len(boxes) == 0:
                boxes = np.zeros((0, 4), dtype=np.int64)
                labels = np.zeros((0,), dtype=np.int64)
                soft_labels = np.zeros((0,), dtype=np.float32)
        else:
            transformed_slices = [z_stack[i] for i in range(self.z_slice_count)]

            if boxes.shape[0] == 0:
                boxes = np.zeros((0, 4), dtype=np.float32)
                labels = np.zeros((0,), dtype=np.int64)
                soft_labels = np.zeros((0,), dtype=np.float32)

        # [3*Z, H, W]: planes concatenated along the channel dimension
        tensor_slices = [torch.from_numpy(sl / 255.).permute(2, 0, 1).type(torch.float32) for sl in transformed_slices]
        img = torch.cat(tensor_slices, dim=0)

        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'soft_labels': torch.as_tensor(soft_labels, dtype=torch.float32),
        }
        return img, target
