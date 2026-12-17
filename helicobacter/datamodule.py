"""Lightning data modules. Both re-sample their patches every epoch (``reload_dataloaders_every_n_epochs=1``)."""
from pathlib import Path

import albumentations as A
import lightning.pytorch as pl
from torch.utils.data import DataLoader

from .dataset import DetectionDataset, ZStackDetectionDataset


class DetectionDataModule(pl.LightningDataModule):
    """2D patches (one plane per sample), used for the 2D FCOS baseline."""

    def __init__(
        self,
        img_dir: str | Path,
        train_json_file: str | Path,
        val_json_file: str | Path,
        box_format: str = 'xyxy',
        sample_slides: str = 'random',
        sample_coords: str = 'random',
        sample_slices: str = 'default',
        default_frame: int = 17,
        num_train_samples: int = 1024,
        num_val_samples: int = 512,
        patch_size: int = 1024,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.img_dir = Path(img_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers

        common = dict(
            img_dir=self.img_dir,
            box_format=box_format,
            sample_slides=sample_slides,
            sample_coords=sample_coords,
            sample_slices=sample_slices,
            default_frame=default_frame,
            patch_size=patch_size,
        )
        self.train_dataset = DetectionDataset(
            json_file=train_json_file, num_samples=num_train_samples, transforms=self.train_transform, **common)
        self.valid_dataset = DetectionDataset(
            json_file=val_json_file, num_samples=num_val_samples, transforms=None, **common)

    @property
    def train_transform(self) -> A.Compose:
        return A.Compose([
            A.D4(p=1),
            A.ColorJitter(brightness=(0.9, 1.1), contrast=(0.9, 1.1), saturation=(0.9, 1.1), hue=(-0.1, 0.1), p=0.5),
            A.Defocus(radius=(1, 3), p=0.3),
        ], bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.3, label_fields=['class_labels', 'soft_labels']))

    def train_dataloader(self) -> DataLoader:
        self.train_dataset._create_samples()
        return DataLoader(dataset=self.train_dataset,
                          batch_size=self.batch_size,
                          shuffle=True,
                          num_workers=self.num_workers,
                          collate_fn=self.train_dataset.collate_fn)

    def val_dataloader(self) -> DataLoader:
        self.valid_dataset._create_samples()
        return DataLoader(dataset=self.valid_dataset,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=self.valid_dataset.collate_fn)


class ZStackDetectionDataModule(pl.LightningDataModule):
    """Z-stack patches ``[3*Z, H, W]`` for ``ZStackFCOS`` / ``ZStackRTDETR`` and for distillation."""

    def __init__(
        self,
        img_dir: str | Path,
        train_json_file: str | Path,
        val_json_file: str | Path,
        sample_slides: str = 'default',
        sample_coords: str = 'random',
        sample_slices: str = 'z_range',
        z_slice_count: int = 3,
        z_sampling_mode: str = 'centered',
        default_center_slice: int = 17,
        use_soft_labels: bool = False,
        num_train_samples: int = 1024,
        num_val_samples: int = 512,
        patch_size: int = 1024,
        batch_size: int = 8,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.img_dir = Path(img_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.z_slice_count = z_slice_count

        common = dict(
            img_dir=self.img_dir,
            sample_slides=sample_slides,
            sample_coords=sample_coords,
            sample_slices=sample_slices,
            z_slice_count=z_slice_count,
            z_sampling_mode=z_sampling_mode,
            default_center_slice=default_center_slice,
            patch_size=patch_size,
            use_soft_labels=use_soft_labels,
        )
        self.train_dataset = ZStackDetectionDataset(
            json_file=train_json_file, num_samples=num_train_samples, transforms=self.train_transform, **common)
        self.valid_dataset = ZStackDetectionDataset(
            json_file=val_json_file, num_samples=num_val_samples, transforms=None, **common)

    @property
    def train_transform(self) -> A.Compose:
        """Augmentations applied identically to every plane (``image1`` ... ``image{Z-1}`` are additional targets)."""
        additional_targets = {f'image{i}': 'image' for i in range(1, self.z_slice_count)}
        return A.Compose([
            A.D4(p=1),
            A.ColorJitter(brightness=(0.9, 1.1), contrast=(0.9, 1.1), saturation=(0.9, 1.1), hue=(-0.1, 0.1), p=0.5),
        ],
            bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.1, label_fields=['class_labels', 'soft_labels']),
            additional_targets=additional_targets,
        )

    def train_dataloader(self) -> DataLoader:
        self.train_dataset._create_samples()
        return DataLoader(dataset=self.train_dataset,
                          batch_size=self.batch_size,
                          shuffle=True,
                          num_workers=self.num_workers,
                          collate_fn=self.train_dataset.collate_fn)

    def val_dataloader(self) -> DataLoader:
        self.valid_dataset._create_samples()
        return DataLoader(dataset=self.valid_dataset,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=self.valid_dataset.collate_fn)
