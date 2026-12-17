"""Model configs (YAML) and the factory that builds / loads detectors from them.

Every trained model is described by a YAML file ``<Detector>_<run_name>.yaml`` next to
its checkpoint. All downstream scripts (``evaluate.py``, ``inference.py``,
``optimize_nms.py``, ``distill.py``) load models exclusively through
``ConfigCreator.load`` + ``ModelFactory.load``.

The ``checkpoint`` entry may be absolute, or relative to the YAML file (the form written by
``train.py``, ``distill.py`` and ``export_model.py``), so a config + checkpoint folder can be
moved or shared as a unit.
"""
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

from .litmodel import BaseDetectionModule
from .models import ZStackFCOS, ZStackRTDETR, make_fcos_model


logger = logging.getLogger(__name__)


def _tuple_constructor(loader, node):
    return tuple(loader.construct_sequence(node))


# configs written by older versions contain python tuples (e.g. anchor sizes)
yaml.SafeLoader.add_constructor('tag:yaml.org,2002:python/tuple', _tuple_constructor)


@dataclass(kw_only=True)
class ModelConfig:
    """Configuration shared by all detectors.

    Attributes:
        model_name: Name identifier of the run.
        detector: One of ``FCOS`` (2D baseline), ``ZStackFCOS``, ``ZStackRTDETR``.
        backbone: ResNet variant, e.g. ``resnet18``.
        checkpoint: Path of the checkpoint (absolute, or relative to the YAML file).
        det_thresh: Detection score threshold (tuned by ``optimize_nms.py``).
        num_classes: Number of object classes.
        extra_blocks: Whether the FPN gets the extra P6/P7 levels (FCOS variants only).
        weights: Torchvision ImageNet weights used to initialise the backbone for training.
        returned_layers: ResNet stages fed to the FPN / neck.
        patch_size: Side length of the square input patches.
        means, stds: Optional input normalisation statistics (ImageNet if None).
        nms_thresh: Image-level NMS IoU threshold applied after the patch predictions
            are merged (tuned by ``optimize_nms.py``). Distinct from the per-patch NMS
            inside the FCOS detectors.
    """
    model_name: str
    detector: str
    backbone: str
    checkpoint: str
    det_thresh: float
    num_classes: int
    extra_blocks: bool
    weights: Optional[str] = None
    returned_layers: Optional[List[int]] = None
    patch_size: int = 512
    means: Optional[List[float]] = None
    stds: Optional[List[float]] = None
    nms_thresh: float = 0.3

    def update(self, new: Dict[str, Any]) -> None:
        for key, value in new.items():
            if not hasattr(self, key):
                raise KeyError(f'{type(self).__name__} has no field {key!r}')
            setattr(self, key, value)

    def save(self, filepath: str | Path) -> None:
        with open(filepath, 'w') as file:
            yaml.dump(asdict(self), file)

    @classmethod
    def load(cls, filepath: str | Path) -> 'ModelConfig':
        with open(filepath, 'r') as file:
            config_dict = yaml.load(file, Loader=yaml.SafeLoader)
        config = cls(**config_dict)
        config.config_dir = Path(filepath).resolve().parent   # not a field: never saved
        return config

    def checkpoint_path(self) -> Path:
        """Resolves ``checkpoint`` against the YAML location.

        Tried in order: the path as given (if absolute / existing), relative to the YAML
        directory, and the checkpoint's file name next to the YAML (for configs that
        record the absolute path of the machine they were trained on).
        """
        ckpt = Path(self.checkpoint)
        config_dir = getattr(self, 'config_dir', None)
        candidates = [ckpt]
        if config_dir is not None:
            candidates += [config_dir / ckpt, config_dir / ckpt.name]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f'Checkpoint of {self.model_name!r} not found. Tried: {[str(c) for c in candidates]}. '
            f'Put the checkpoint next to the YAML file and set `checkpoint:` to its file name.'
        )


@dataclass(kw_only=True)
class FCOS_Config(ModelConfig):
    """2D FCOS baseline (single plane in)."""


@dataclass(kw_only=True)
class ZStackFCOS_Config(ModelConfig):
    num_z_slices: int
    backbone_type: str
    fusion_type: str
    head_type: str
    anchor_scale: int = 1
    matcher: str = 'standard'
    atss_anchor_scale: float = 8.0
    simota_center_radius: float = 2.5
    simota_candidate_k: int = 10
    simota_iou_weight: float = 3.0
    simota_soft_weight: bool = True


@dataclass(kw_only=True)
class ZStackRTDETR_Config(ModelConfig):
    num_z_slices: int
    backbone_type: str
    fusion_type: str
    num_queries: int = 300
    num_decoder_layers: int = 6


CONFIG_MAPPING = {
    'FCOS': FCOS_Config,
    'ZStackFCOS': ZStackFCOS_Config,
    'ZStackRTDETR': ZStackRTDETR_Config,
}

MODEL_MAPPINGS = {
    'FCOS': make_fcos_model,
    'ZStackFCOS': ZStackFCOS,
    'ZStackRTDETR': ZStackRTDETR,
}

Z_STACK_DETECTORS = ('ZStackFCOS', 'ZStackRTDETR')


class ConfigCreator:
    """Creates and loads model configurations."""

    @staticmethod
    def create(settings: Dict[str, Any]) -> ModelConfig:
        detector = settings['detector']
        if detector not in CONFIG_MAPPING:
            raise ValueError(f"Model {detector} not supported. Choose from {list(CONFIG_MAPPING)}.")
        return CONFIG_MAPPING[detector](**settings)

    @staticmethod
    def load(filepath: str | Path) -> ModelConfig:
        """Loads a config; the detector type is read from the YAML's ``detector`` entry."""
        with open(filepath, 'r') as file:
            detector = (yaml.load(file, Loader=yaml.SafeLoader) or {}).get('detector')
        if detector not in CONFIG_MAPPING:
            raise ValueError(f"{filepath}: unknown detector {detector!r}. Choose from {list(CONFIG_MAPPING)}.")
        return CONFIG_MAPPING[detector].load(filepath)


def load_state_dict_file(path: str | Path) -> Dict[str, torch.Tensor]:
    """Reads the weights of a Lightning checkpoint or of a plain ``state_dict`` file."""
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        # Lightning checkpoints written by training runs can carry non-tensor objects
        # (callback state, hyper-parameters). Only load checkpoints you trust.
        logger.warning(f'{path}: not loadable with weights_only=True, falling back to full unpickling.')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt


class ModelFactory:
    """Builds detectors from configs and loads their trained weights."""

    @staticmethod
    def create(config: ModelConfig, module_kwargs: Dict[str, Any] = None, **overrides) -> BaseDetectionModule:
        """Builds a new (untrained) Lightning module, ready for ``trainer.fit``."""
        model = ModelFactory.build(config, **overrides)
        return BaseDetectionModule(model, **(module_kwargs or {}))

    @staticmethod
    def model_kwargs(config: ModelConfig, det_thresh: float = None) -> Dict[str, Any]:
        """Constructor arguments of the detector described by ``config``."""
        kwargs = {
            'backbone': config.backbone,
            'det_thresh': config.det_thresh if det_thresh is None else det_thresh,
            'num_classes': config.num_classes,
            'returned_layers': config.returned_layers,
            'weights': config.weights,
            'patch_size': config.patch_size,
            'image_mean': config.means,
            'image_std': config.stds,
        }
        if isinstance(config, (FCOS_Config, ZStackFCOS_Config)):
            kwargs['extra_blocks'] = config.extra_blocks

        if isinstance(config, (ZStackFCOS_Config, ZStackRTDETR_Config)):
            kwargs.update({
                'num_z_slices': config.num_z_slices,
                'backbone_type': config.backbone_type,
                'fusion_type': config.fusion_type,
            })
        if isinstance(config, ZStackFCOS_Config):
            kwargs.update({
                'head_type': config.head_type,
                'anchor_scale': config.anchor_scale,
                'atss_anchor_scale': config.atss_anchor_scale,
                'matcher': config.matcher,
                'simota_center_radius': config.simota_center_radius,
                'simota_candidate_k': config.simota_candidate_k,
                'simota_iou_weight': config.simota_iou_weight,
                'simota_soft_weight': config.simota_soft_weight,
            })
        if isinstance(config, ZStackRTDETR_Config):
            kwargs.update({
                'num_queries': config.num_queries,
                'num_decoder_layers': config.num_decoder_layers,
            })
        return kwargs

    @staticmethod
    def build(config: ModelConfig, det_thresh: float = None, **overrides) -> torch.nn.Module:
        """Instantiates a detector from ``config`` without trained weights.

        The backbone is initialised with ``config.weights`` (ImageNet) unless overridden;
        ``overrides`` replace / extend the constructor arguments (e.g. ``weights=None`` or
        ``trainable_backbone_layers=3``).
        """
        kwargs = {**ModelFactory.model_kwargs(config, det_thresh), **overrides}
        return MODEL_MAPPINGS[config.detector](**kwargs)

    @staticmethod
    def load(config: ModelConfig, det_thresh: float = None, strict: bool = True) -> BaseDetectionModule:
        """Loads a trained detector (config + checkpoint).

        The ImageNet backbone download is skipped since the checkpoint holds all weights.
        With ``strict`` (default) a checkpoint that does not match the architecture, e.g. one
        trained with an older version of a fusion module, raises instead of silently running
        with randomly initialised layers.
        """
        model = ModelFactory.build(config, det_thresh, weights=None)
        module = BaseDetectionModule(model)
        path = config.checkpoint_path()
        result = module.load_state_dict(load_state_dict_file(path), strict=False)
        if strict and (result.missing_keys or result.unexpected_keys):
            raise RuntimeError(
                f'{path} does not match the {config.detector} architecture of {config.model_name!r}.\n'
                f'  missing keys ({len(result.missing_keys)}): {result.missing_keys[:5]}\n'
                f'  unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:5]}\n'
                f'Was the checkpoint trained with a different version of the code?'
            )
        return module
