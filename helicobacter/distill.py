"""Cross-plane distillation: z-stack teacher -> single-plane student.

The z-stack is treated as *privileged information*: available while training,
absent at deployment. A frozen teacher (``num_z_slices = Z``) sees the full
stack; the student (``num_z_slices = 1``) sees ONE plane carved out of the exact
same patch tensor, so the two feature pyramids are pixel-aligned by construction
and can be compared without adapters.

Two transfer signals are available and combine freely:

* **feature imitation** — L2 between the teacher's z-fused feature maps and the
  student's single-plane maps. Feature shapes are Z-independent for both
  ``ZStackFCOS`` (FPN output) and ``ZStackRTDETR`` (fused pre-FPN maps, or the
  hybrid-encoder output), so this is a direct tensor comparison.
* **box distillation** — the teacher's confident detections are merged into the
  student's targets carrying ``soft_labels`` = teacher score. This reuses the
  soft-label machinery both detectors already implement (``SoftFCOSHead`` /
  ``QFLFCOSHead`` quality targets, ``RTDETRCriterion`` VFL quality targets), so
  low-confidence teacher boxes are automatically down-weighted rather than
  treated as hard ground truth. It is the repo's offline two-stage WBF
  pseudo-label merge, run online with the z-teacher in place of the ensemble.

Teacher and student must be the same detector class: box distillation copies the
teacher's predicted ``labels`` straight into the student's targets, which is only
meaningful within one label convention, and feature imitation needs matching
pyramid shapes.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import logging
import torch
from torch import Tensor, nn
from torchvision.ops import box_iou

from .litmodel import BaseDetectionModule
from .models import ZStackFCOS, ZStackRTDETR


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Plane selection
# --------------------------------------------------------------------------- #
def take_plane(images: Tensor, planes: Tensor) -> Tensor:
    """Carve one z-plane per sample out of a batched z-stack.

    Args:
        images: ``[B, 3*Z, H, W]`` z-stack batch as produced by
            ``ZStackDetectionDataset.collate_fn``.
        planes: ``[B]`` long tensor of plane indices in ``[0, Z)``.

    Returns:
        ``[B, 3, H, W]`` — the selected plane of each sample. Slicing the
        already-augmented stack (rather than re-reading the slide) guarantees the
        student sees exactly the pixels the teacher saw at that plane.
    """
    return torch.stack(
        [images[b, 3 * int(p):3 * int(p) + 3] for b, p in enumerate(planes)], dim=0
    )


# --------------------------------------------------------------------------- #
# Feature taps
# --------------------------------------------------------------------------- #
def feature_module(model: nn.Module, point: str) -> nn.Module:
    """Return the submodule whose output is used for feature imitation.

    ``'backbone'`` taps the z-fused representation itself — for ``ZStackFCOS``
    the FPN output, for ``ZStackRTDETR`` the fused pre-FPN maps. ``'neck'`` is
    RT-DETR only and taps the hybrid encoder.
    """
    if isinstance(model, ZStackFCOS):
        if point != 'backbone':
            raise ValueError(
                f"ZStackFCOS has no '{point}' tap; only 'backbone' (the FPN output) exists."
            )
        return model.fcos.backbone

    if isinstance(model, ZStackRTDETR):
        if point == 'backbone':
            return model.backbone
        if point == 'neck':
            return model.encoder
        raise ValueError(f"unknown feature point {point!r} for ZStackRTDETR")

    raise TypeError(f"unsupported model type for distillation: {type(model).__name__}")


def _as_feature_list(out) -> List[Tensor]:
    """Normalise a backbone/neck output to an ordered list of feature maps."""
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        return list(out.values())
    return list(out)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def foreground_mask(
    targets: List[Dict[str, Tensor]],
    shape: Tuple[int, int, int, int],
    image_size: Tuple[int, int],
    fg_weight: float,
) -> Tensor:
    """Build a ``[B, 1, h, w]`` weight map: ``fg_weight`` inside GT boxes, 1 outside.

    H. pylori occupy a tiny fraction of each patch, so an unweighted feature loss
    is dominated by background. Upweighting box interiors focuses the transfer on
    the locations where z-information actually matters.
    """
    B, _, h, w = shape
    H, W = image_size
    mask = torch.ones(B, 1, h, w, device=targets[0]['boxes'].device)
    sx, sy = w / W, h / H

    for b, t in enumerate(targets):
        boxes = t['boxes']
        if boxes.numel() == 0:
            continue
        x1 = (boxes[:, 0] * sx).floor().clamp(0, w - 1).long()
        y1 = (boxes[:, 1] * sy).floor().clamp(0, h - 1).long()
        x2 = (boxes[:, 2] * sx).ceil().clamp(1, w).long()
        y2 = (boxes[:, 3] * sy).ceil().clamp(1, h).long()
        for i in range(boxes.shape[0]):
            mask[b, 0, y1[i]:y2[i], x1[i]:x2[i]] = fg_weight

    return mask


def feature_imitation_loss(
    teacher_feats: Sequence[Tensor],
    student_feats: Sequence[Tensor],
    targets: List[Dict[str, Tensor]],
    image_size: Tuple[int, int],
    fg_weight: float = 1.0,
    normalize: bool = False,
) -> Tensor:
    """Mean over pyramid levels of the (optionally foreground-weighted) L2 gap.

    Args:
        normalize: standardise each level by the teacher's per-level mean/std
            before comparing, so levels with larger activations do not dominate.
    """
    if len(teacher_feats) != len(student_feats):
        raise RuntimeError(
            f"teacher produced {len(teacher_feats)} feature levels, "
            f"student produced {len(student_feats)}"
        )

    total = teacher_feats[0].new_zeros(())
    for level, (tf, sf) in enumerate(zip(teacher_feats, student_feats)):
        tf = tf.detach()
        if tf.shape != sf.shape:
            raise RuntimeError(
                f"feature shape mismatch at level {level}: teacher {tuple(tf.shape)} "
                f"vs student {tuple(sf.shape)}. Teacher and student must share "
                f"backbone/returned_layers; only num_z_slices may differ."
            )

        if normalize:
            mu, sigma = tf.mean(), tf.std().clamp_min(1e-5)
            tf, sf = (tf - mu) / sigma, (sf - mu) / sigma

        diff = (sf - tf).pow(2)
        if fg_weight != 1.0:
            diff = diff * foreground_mask(targets, tf.shape, image_size, fg_weight)
        total = total + diff.mean()

    return total / len(teacher_feats)


@torch.no_grad()
def merge_teacher_boxes(
    targets: List[Dict[str, Tensor]],
    detections: List[Dict[str, Tensor]],
    score_thresh: float = 0.3,
    iou_thresh: float = 0.3,
    max_boxes: Optional[int] = 100,
    min_size: float = 1.0,
) -> List[Dict[str, Tensor]]:
    """Add the teacher's novel detections to the targets as soft-labelled boxes.

    A teacher box overlapping an existing GT box above ``iou_thresh`` is dropped —
    the annotation wins, exactly as in the offline pseudo-label merge. Surviving
    boxes enter with ``soft_labels`` = teacher score, so the student's loss
    down-weights them in proportion to the teacher's confidence.

    Degenerate detections are filtered out: a predicted box lying partly outside
    the patch is clipped to the border by the detector's postprocessing and can
    come back with zero width or height, which the student's loss rejects.
    """
    merged = []
    for t, d in zip(targets, detections):
        boxes, scores = d['boxes'], d['scores']
        labels = d['labels']

        keep = scores >= score_thresh
        keep &= (boxes[:, 2] - boxes[:, 0]) > min_size
        keep &= (boxes[:, 3] - boxes[:, 1]) > min_size
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

        if boxes.numel() and t['boxes'].numel():
            novel = box_iou(boxes, t['boxes'].to(boxes.device)).max(dim=1).values < iou_thresh
            boxes, scores, labels = boxes[novel], scores[novel], labels[novel]

        if max_boxes is not None and boxes.shape[0] > max_boxes:
            idx = scores.topk(max_boxes).indices
            boxes, scores, labels = boxes[idx], scores[idx], labels[idx]

        device = t['boxes'].device
        soft = t.get(
            'soft_labels', torch.ones(t['labels'].shape[0], device=device, dtype=torch.float32)
        )
        merged.append({
            **t,
            'boxes': torch.cat([t['boxes'], boxes.to(device)]),
            'labels': torch.cat([t['labels'], labels.to(device=device, dtype=t['labels'].dtype)]),
            'soft_labels': torch.cat([soft, scores.to(device=device, dtype=torch.float32)]),
        })
    return merged


# --------------------------------------------------------------------------- #
# Warm initialisation
# --------------------------------------------------------------------------- #
def warm_init_from_teacher(student: nn.Module, teacher: nn.Module) -> Tuple[int, int, float]:
    """Copy every shape-compatible teacher tensor into the student.

    With ``fusion_type='cross_attention'`` every fusion parameter is per-token and
    therefore Z-independent, so the whole network transfers except the length-Z
    ``z_weights`` vector — the student starts as the teacher minus depth. With
    ``spatial_channel`` only the first projection conv is Z-dependent
    (``Conv2d(C*Z -> hidden)``); it is skipped, while the rest of the projection
    stack transfers.

    Returns:
        ``(n_transferred, n_skipped, fraction_of_student_params_covered)``
    """
    s_sd, t_sd = student.state_dict(), teacher.state_dict()
    transferred, skipped, covered, total = 0, 0, 0, 0

    for key, value in s_sd.items():
        total += value.numel()
        if key in t_sd and t_sd[key].shape == value.shape:
            s_sd[key] = t_sd[key].clone()
            transferred += 1
            covered += value.numel()
        else:
            skipped += 1
            logger.debug(f"warm init skipped {key}")

    student.load_state_dict(s_sd)
    return transferred, skipped, covered / max(total, 1)


# --------------------------------------------------------------------------- #
# Lightning module
# --------------------------------------------------------------------------- #
class DistillationModule(BaseDetectionModule):
    """Trains a single-plane student against a frozen z-stack teacher.

    The student is stored as ``self.model``, so checkpoints written by this
    module (after ``on_save_checkpoint`` strips the teacher) are ordinary
    ``BaseDetectionModule`` checkpoints — ``evaluate.py``, ``inference.py`` and
    ``optimize_nms.py`` load them through the normal ``ConfigCreator`` /
    ``ModelFactory`` path with no special-casing.

    Args:
        student: the ``num_z_slices=1`` detector to train.
        teacher: the trained z-stack detector; frozen and kept in eval mode.
        w_hard: weight on the student's own detection loss against the targets.
        w_feat: weight on the feature imitation loss.
        feature_point: ``'backbone'`` or (RT-DETR only) ``'neck'``.
        fg_weight: feature-loss weight inside GT boxes; 1.0 disables weighting.
        normalize_feats: standardise features per level before comparing.
        distill_boxes: merge the teacher's novel detections into the targets.
        student_plane: ``'random'`` samples a plane uniformly per sample each
            step — this is what makes the student robust to focus quality, which
            is the condition on a single-plane dataset where focus is not
            controlled. ``'center'`` always takes the middle plane, which for a
            ``z_sampling_mode='centered'`` stack is ``default_frame``.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        w_hard: float = 1.0,
        w_feat: float = 1.0,
        feature_point: str = 'backbone',
        fg_weight: float = 1.0,
        normalize_feats: bool = False,
        distill_boxes: bool = True,
        teacher_score_thresh: float = 0.3,
        merge_iou_thresh: float = 0.3,
        max_teacher_boxes: int = 100,
        student_plane: str = 'random',
        **module_kwargs,
    ):
        super().__init__(model=student, **module_kwargs)

        if student_plane not in ('random', 'center'):
            raise ValueError(f"student_plane must be 'random' or 'center', got {student_plane!r}")
        if type(student) is not type(teacher):
            raise TypeError(
                f"teacher ({type(teacher).__name__}) and student ({type(student).__name__}) "
                f"must be the same detector class"
            )

        self.teacher = teacher.eval().requires_grad_(False)
        self.num_z_slices = teacher.num_z_slices

        self.w_hard = w_hard
        self.w_feat = w_feat
        self.fg_weight = fg_weight
        self.normalize_feats = normalize_feats
        self.distill_boxes = distill_boxes
        self.teacher_score_thresh = teacher_score_thresh
        self.merge_iou_thresh = merge_iou_thresh
        self.max_teacher_boxes = max_teacher_boxes
        self.student_plane = student_plane

        # Tap features via forward hooks so neither model's forward needs changing.
        self._feats: Dict[str, List[Tensor]] = {}
        if w_feat > 0:
            feature_module(teacher, feature_point).register_forward_hook(self._hook('teacher'))
            feature_module(student, feature_point).register_forward_hook(self._hook('student'))

    def _hook(self, key: str):
        def hook(_module, _inputs, output):
            self._feats[key] = _as_feature_list(output)
        return hook

    def train(self, mode: bool = True):
        """Keep the teacher in eval mode so its BatchNorm stats never update."""
        super().train(mode)
        self.teacher.eval()
        return self

    def on_save_checkpoint(self, checkpoint: Dict) -> None:
        """Drop teacher weights so the checkpoint is a plain student checkpoint."""
        state = checkpoint.get('state_dict', {})
        for key in [k for k in state if k.startswith('teacher.')]:
            del state[key]

    def _planes(self, batch_size: int, device: torch.device) -> Tensor:
        if self.student_plane == 'center':
            return torch.full((batch_size,), self.num_z_slices // 2, device=device, dtype=torch.long)
        return torch.randint(0, self.num_z_slices, (batch_size,), device=device)

    def training_step(self, batch, batch_idx: int) -> Tensor:
        images, targets = batch                      # images: [B, 3*Z, H, W]
        planes = self._planes(images.shape[0], images.device)
        student_images = take_plane(images, planes)

        # Teacher: full stack, frozen, eval. One pass yields both the features
        # (via hook) and the detections used for box distillation.
        if self.w_feat > 0 or self.distill_boxes:
            with torch.no_grad():
                detections = self.teacher(list(images))
            if self.distill_boxes:
                targets = merge_teacher_boxes(
                    targets, detections,
                    score_thresh=self.teacher_score_thresh,
                    iou_thresh=self.merge_iou_thresh,
                    max_boxes=self.max_teacher_boxes,
                )

        loss_dict = self.model(list(student_images), targets)
        det_loss = sum(loss_dict.values())

        loss = self.w_hard * det_loss
        feat_loss = None
        if self.w_feat > 0:
            feat_loss = feature_imitation_loss(
                self._feats['teacher'], self._feats['student'], targets,
                image_size=student_images.shape[-2:],
                fg_weight=self.fg_weight,
                normalize=self.normalize_feats,
            )
            loss = loss + self.w_feat * feat_loss
        self._feats.clear()

        bs = self.hparams.batch_size
        self.log('train/loss', loss, prog_bar=True, on_epoch=True, batch_size=bs)
        self.log('train/det_loss', det_loss, on_epoch=True, batch_size=bs)
        if feat_loss is not None:
            self.log('train/feat_loss', feat_loss, prog_bar=True, on_epoch=True, batch_size=bs)
        self.log_dict(
            {f'train/{name}': value for name, value in loss_dict.items()},
            on_epoch=True, batch_size=bs,
        )
        return loss

    def _shared_evaluation_step(self, batch, batch_idx: int) -> None:
        """Validate the student on a single plane — the deployment condition."""
        images, targets = batch
        planes = torch.full(
            (images.shape[0],), self.num_z_slices // 2, device=images.device, dtype=torch.long
        )
        preds = self.model(list(take_plane(images, planes)))
        self._feats.clear()
        self.metric.update(preds, targets)
