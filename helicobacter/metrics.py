"""Detection metrics: F1 at a fixed threshold, AP@0.5, FROC and case-level (clinical) metrics."""
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch

from torchmetrics.detection import MeanAveragePrecision
from .dataset import read_json_data


def _F1_score_iou(
    annos: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    det_thresh: float,
    iou_thresh: float = 0.5) -> Tuple[float, int, int, int]:
    """Computes F1, TP, FP, FN scores using IOU matching.

    Args:
        annos (np.ndarray): array of bounding box coordinates in the format [xmin,ymin,xmax,ymax].
        boxes (np.ndarray): predicted bounding boxes in the format [xmin,ymin,xmax,ymax].
        scores (np.ndarray): predicted scores.
        det_thresh (float): detection threshold.
        iou_thresh (float, optional): IOU threshold for a match. Defaults to 0.5.

    Returns:
        Tuple[float, int, int, int]: f1, tp, fp, fn.
    """
    # filter detections by threshold
    keep = scores > det_thresh
    boxes = boxes[keep]

    # drop NaN placeholder rows used to mark negative (empty) annotated regions
    annos = _filter_valid_boxes(annos)

    eps = 1e-12

    if len(annos) == 0 and len(boxes) == 0:
        return 1.0, 0, 0, 0
    if len(boxes) == 0:
        return 0.0, 0, 0, len(annos)
    if len(annos) == 0:
        return 0.0, 0, len(boxes), 0

    # compute pairwise IOU matrix [num_annos x num_boxes]
    iou_matrix = _compute_iou_matrix(annos, boxes)

    # greedy matching: assign each gt to the best predicted box
    matched_gt = set()
    matched_pred = set()

    # sort by IOU descending for greedy matching
    iou_pairs = np.argwhere(iou_matrix >= iou_thresh)
    iou_vals = iou_matrix[iou_pairs[:, 0], iou_pairs[:, 1]]
    sorted_idx = np.argsort(-iou_vals)
    iou_pairs = iou_pairs[sorted_idx]

    for gt_idx, pred_idx in iou_pairs:
        if gt_idx not in matched_gt and pred_idx not in matched_pred:
            matched_gt.add(gt_idx)
            matched_pred.add(pred_idx)

    TP = len(matched_gt)
    FP = len(boxes) - TP
    FN = len(annos) - TP

    F1 = (2 * TP) / ((2 * TP) + FP + FN + eps)

    return F1, TP, FP, FN


def _F1_score_iou_overlapping(
    annos: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    det_thresh: float,
    iou_thresh: float = 0.5) -> Tuple[float, int, int, int]:
    """F1 with many-to-one matching: one prediction can cover multiple GT boxes.
    
    A GT is TP if ANY prediction (above threshold) has IOU >= iou_thresh with it.
    A prediction is FP if it has IOU < iou_thresh with ALL GT boxes.
    """
    keep = scores > det_thresh
    boxes = boxes[keep]

    # drop NaN placeholder rows used to mark negative (empty) annotated regions
    annos = _filter_valid_boxes(annos)

    eps = 1e-12

    if len(annos) == 0 and len(boxes) == 0:
        return 1.0, 0, 0, 0
    if len(boxes) == 0:
        return 0.0, 0, 0, len(annos)
    if len(annos) == 0:
        return 0.0, 0, len(boxes), 0

    # IOU matrix: [num_annos x num_boxes]
    iou_matrix = _compute_iou_matrix(annos, boxes)

    # a GT is matched if ANY prediction covers it
    gt_matched = (iou_matrix >= iou_thresh).any(axis=1)  # [num_annos]

    # a prediction is a FP if it covers NO GT
    pred_matched = (iou_matrix >= iou_thresh).any(axis=0)  # [num_boxes]

    TP = int(gt_matched.sum())
    FN = len(annos) - TP
    FP = int((~pred_matched).sum())

    F1 = (2 * TP) / ((2 * TP) + FP + FN + eps)

    return F1, TP, FP, FN


def _compute_iou_matrix(annos: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Computes pairwise IOU between two sets of boxes.

    Args:
        annos (np.ndarray): [N, 4] in format [xmin, ymin, xmax, ymax].
        boxes (np.ndarray): [M, 4] in format [xmin, ymin, xmax, ymax].

    Returns:
        np.ndarray: IOU matrix of shape [N, M].
    """
    x1 = np.maximum(annos[:, 0][:, None], boxes[:, 0][None, :])
    y1 = np.maximum(annos[:, 1][:, None], boxes[:, 1][None, :])
    x2 = np.minimum(annos[:, 2][:, None], boxes[:, 2][None, :])
    y2 = np.minimum(annos[:, 3][:, None], boxes[:, 3][None, :])

    inter_w = np.maximum(0, x2 - x1)
    inter_h = np.maximum(0, y2 - y1)
    intersection = inter_w * inter_h

    area_annos = (annos[:, 2] - annos[:, 0]) * (annos[:, 3] - annos[:, 1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    union = area_annos[:, None] + area_boxes[None, :] - intersection

    return intersection / (union + 1e-12)


def _filter_valid_boxes(boxes: np.ndarray) -> np.ndarray:
    """Drops NaN placeholder boxes used to mark negative (empty) annotated regions.

    Negative cases are stored with NaN bounding-box coordinates (see the NaN guard
    in `optimize_threshold`), so a row of NaNs means 'annotated region, no object'.

    Args:
        boxes (np.ndarray): [N, 4] boxes, possibly containing NaN placeholder rows.

    Returns:
        np.ndarray: [M, 4] array containing only valid (non-NaN) boxes.
    """
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 4))
    boxes = np.asarray(boxes, dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        return np.empty((0, 4))
    valid = ~np.isnan(boxes).any(axis=1)
    return boxes[valid]


# Default FROC operating points (FP-per-image budgets), CAMELYON16 convention.
# The mean sensitivity over these points is the single-number FROC score.
DEFAULT_FROC_FP_POINTS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def _match_detections_by_score(
    annos: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.5) -> Tuple[np.ndarray, np.ndarray, int]:
    """Greedy, score-ordered TP/FP labelling of predictions for FROC analysis.

    Unlike the F1 helpers (which match at a single det_thresh), this labels every
    prediction *once*, independent of any threshold, by walking predictions from
    highest to lowest score and letting each claim at most one still-unmatched GT
    object. This threshold-free labelling is what a FROC curve is built from and
    matches the convention used by COCO AP and the CAMELYON16 FROC.

    Args:
        annos (np.ndarray): GT boxes [N, 4] (NaN placeholder rows for negative
            regions are dropped, leaving N_gt = 0).
        boxes (np.ndarray): predicted boxes [M, 4].
        scores (np.ndarray): predicted scores [M].
        iou_thresh (float): IoU threshold for a match.

    Returns:
        Tuple[np.ndarray, np.ndarray, int]: scores sorted descending, aligned
        boolean TP mask, and the number of GT objects.
    """
    annos = _filter_valid_boxes(annos)
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n_gt = len(annos)

    if len(boxes) == 0:
        return np.empty(0), np.empty(0, dtype=bool), n_gt

    # label predictions in descending score order
    order = np.argsort(-scores)
    scores_sorted = scores[order]
    boxes = boxes[order]
    is_tp = np.zeros(len(boxes), dtype=bool)

    if n_gt == 0:
        # negative region: every prediction is a false positive
        return scores_sorted, is_tp, 0

    # IoU is the affinity; a pair is a valid match above ``iou_thresh``
    affinity = _compute_iou_matrix(annos, boxes)
    thresh = iou_thresh

    matched_gt = np.zeros(n_gt, dtype=bool)
    for j in range(len(boxes)):
        candidates = np.where((affinity[:, j] >= thresh) & (~matched_gt))[0]
        if candidates.size:
            i = candidates[np.argmax(affinity[candidates, j])]
            matched_gt[i] = True
            is_tp[j] = True

    return scores_sorted, is_tp, n_gt


def compute_froc(
    scores: np.ndarray,
    is_tp: np.ndarray,
    n_gt_total: int,
    n_images: int,
    fp_points: Tuple[float, ...] = DEFAULT_FROC_FP_POINTS,
    max_fp: float = 8.0,
    n_auc_points: int = 50) -> Dict[str, Any]:
    """Builds the FROC curve and summarizes it as the FROC-AUC.

    FROC (Free-response ROC) plots detection sensitivity (recall) against the mean
    number of false positives per image as the score threshold is lowered. It needs
    no fixed operating threshold, which makes it the natural metric for free-response
    detection where the number of 'negatives' per image is undefined.

    The single `froc_score` is the area under this curve for FPPI in [0, max_fp]:
    the (fppi, sensitivity) curve is linearly interpolated onto `n_auc_points`
    evenly spaced FPPI values and integrated with the trapezoidal rule.

    Args:
        scores (np.ndarray): per-prediction scores pooled over all images.
        is_tp (np.ndarray): per-prediction TP/FP labels aligned with `scores`.
        n_gt_total (int): total number of GT objects pooled over all images.
        n_images (int): number of evaluated images (normalizes the FP counts).
        fp_points (Tuple[float, ...]): FP-per-image budgets to additionally
            report sensitivity at (informational only, not used for `froc_score`).
        max_fp (float): upper FPPI bound of the AUC integration range.
        n_auc_points (int): number of evenly spaced FPPI samples used for the
            trapezoidal integration.

    Returns:
        Dict[str, Any]: full curve (`fppi`, `sensitivity`), per-point sensitivities
        (`sensitivity_at`), the summary `froc_score` (AUC over [0, max_fp]), and
        the `n_gt`/`n_images` used.
    """
    eps = 1e-12
    fp_points = tuple(float(p) for p in fp_points)

    # undefined without positives or images
    if n_gt_total == 0 or n_images == 0:
        return {
            "froc_score": float("nan"),
            "sensitivity_at": {str(p): float("nan") for p in fp_points},
            "fppi": [],
            "sensitivity": [],
            "n_gt": int(n_gt_total),
            "n_images": int(n_images),
        }

    scores = np.asarray(scores, dtype=float)
    is_tp = np.asarray(is_tp, dtype=bool)

    if scores.size == 0:
        return {
            "froc_score": 0.0,
            "sensitivity_at": {str(p): 0.0 for p in fp_points},
            "fppi": [0.0],
            "sensitivity": [0.0],
            "n_gt": int(n_gt_total),
            "n_images": int(n_images),
        }

    # sweep threshold high -> low by sorting predictions on score
    order = np.argsort(-scores)
    tp_sorted = is_tp[order]
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(~tp_sorted)

    sensitivity = cum_tp / (n_gt_total + eps)
    fppi = cum_fp / n_images

    # sensitivity achievable without exceeding each FP-per-image budget
    # (kept for reporting; no longer used to derive froc_score)
    sens_at = {}
    for p in fp_points:
        mask = fppi <= p
        sens_at[str(p)] = float(sensitivity[mask].max()) if mask.any() else 0.0

    # FROC-AUC: fppi/sensitivity are already non-decreasing (cumulative over
    # score-sorted predictions), so they can be interpolated directly without
    # an extra sort-by-fppi step.
    fppi_eval = np.linspace(0.0, max_fp, n_auc_points)
    sensitivity_interp = np.interp(
        fppi_eval, fppi, sensitivity, left=0.0, right=float(sensitivity[-1])
    )
    froc_score = float(np.trapezoid(sensitivity_interp, fppi_eval))

    return {
        "froc_score": froc_score,
        "sensitivity_at": sens_at,
        "fppi": fppi.tolist(),
        "sensitivity": sensitivity.tolist(),
        "n_gt": int(n_gt_total),
        "n_images": int(n_images),
    }


def clinical_case_metrics(case_labels: Dict[str, Tuple[bool, bool]]) -> Dict[str, float]:
    """Case-level (slide-level) detection metrics for the clinical setting.

    Each case is reduced to a binary label: positive if any H. pylori object is
    present/detected, negative otherwise. This answers the clinically relevant
    question 'is this case infected?' rather than how accurately individual
    bacteria are localized. Because cases are typically imbalanced and missing an
    infected case is costlier than a false alarm, sensitivity and specificity (and
    PPV/NPV/balanced accuracy) are the meaningful numbers, not plain accuracy.

    Args:
        case_labels (Dict[str, Tuple[bool, bool]]): mapping case -> (gt_positive,
            pred_positive).

    Returns:
        Dict[str, float]: confusion-matrix counts and derived metrics.
    """
    eps = 1e-12
    tp = fp = tn = fn = 0
    for gt_pos, pred_pos in case_labels.values():
        if gt_pos and pred_pos:
            tp += 1
        elif gt_pos and not pred_pos:
            fn += 1
        elif not gt_pos and pred_pos:
            fp += 1
        else:
            tn += 1

    n = tp + fp + tn + fn
    sensitivity = tp / (tp + fn + eps)   # recall / true positive rate
    specificity = tn / (tn + fp + eps)   # true negative rate
    ppv = tp / (tp + fp + eps)           # positive predictive value (precision)
    npv = tn / (tn + fn + eps)           # negative predictive value
    accuracy = (tp + tn) / (n + eps)
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    f1 = (2 * tp) / ((2 * tp) + fp + fn + eps)

    return {
        "n_cases": n,
        "n_positive": tp + fn,
        "n_negative": tn + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1_score": f1,
    }


def optimize_threshold(
    dataset: pd.DataFrame,
    preds: Dict[str, np.ndarray],
    min_thresh: float = 0.3,
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Optimizes the detection threshold based on F1-score over a range of thresholds.

    Args:
        dataset (pd.DataFrame): Dataset for optimization.
        preds (Dict[str, np.ndarray]): Predictions to evaluate.
        min_thresh (float, optional): Minimum threshold. Defaults to 0.3.

    Returns:
        Tuple[float, float, np.ndarray, np.ndarray]: Best threshold, best F1-score, all F1-scores, all thresholds
    """

    F1dict = dict()

    TPd, FPd, FNd, F1d = dict(), dict(), dict(), dict()
    thresholds = np.round(np.arange(min_thresh,0.99,0.001), decimals=3)

    for resfile in preds:
        boxes = np.array(preds[resfile]['boxes'])

        TP, FP, FN = 0,0,0
        TPd[resfile] = list()
        FPd[resfile] = list()
        FNd[resfile] = list()
        F1d[resfile] = list()

        if (boxes.shape[0]>0):
            score = preds[resfile]['scores']
            
            # get annotations
            annos = dataset[['xmin', 'ymin', 'xmax', 'ymax']].loc[dataset.file_name == resfile].values

            # drop NaN placeholder rows used to mark negative (empty) annotated regions
            annos = _filter_valid_boxes(annos)

            for det_thres in thresholds:
                F1,TP,FP,FN = _F1_score_iou(annos, boxes, score, det_thres)
                TPd[resfile] += [TP]
                FPd[resfile] += [FP]
                FNd[resfile] += [FN]
                F1d[resfile] += [F1]
        else:
            for det_thres in thresholds:
                TPd[resfile] += [0]
                FPd[resfile] += [0]
                FNd[resfile] += [0]
                F1d[resfile] += [0]
            F1 = 0
            
        F1dict[resfile]=F1

    allTP = np.zeros(len(thresholds))
    allFP = np.zeros(len(thresholds))
    allFN = np.zeros(len(thresholds))
    allF1 = np.zeros(len(thresholds))
    allF1M = np.zeros(len(thresholds))

    for k in range(len(thresholds)):
        allTP[k] = np.sum([TPd[x][k] for x in preds])
        allFP[k] = np.sum([FPd[x][k] for x in preds])
        allFN[k] = np.sum([FNd[x][k] for x in preds])
        allF1[k] = 2*allTP[k] / (2*allTP[k] + allFP[k] + allFN[k])
        allF1M[k] = np.mean([F1d[x][k] for x in preds])

    return thresholds[np.argmax(allF1)], np.max(allF1), allF1, thresholds





class HelicobacterEvaluation:
    def __init__(
            self, 
            json_file: str | Path | pd.DataFrame,
            preds: Dict[str, Dict[str, Any]],
            det_thresh: float,
            output_file: str = None,
            box_format: str = 'xyxy',
            iou_thresh: float = 0.5,
            min_objects: int = 1,
            matching: str = 'iou',
            froc_fp_points: Tuple[float, ...] = DEFAULT_FROC_FP_POINTS,
            froc_max_fp: float = 8.0,
            froc_auc_points: int = 50
    ) -> None:
        self.gt_file = json_file
        self.preds = preds
        self.output_file = output_file
        self.det_thresh = det_thresh
        self.box_format = box_format
        self.iou_thresh = iou_thresh
        self.matching = matching
        self.froc_fp_points = froc_fp_points
        self.froc_max_fp = froc_max_fp
        self.froc_auc_points = froc_auc_points
        self.min_objects = min_objects          # case counts as clinically positive if at least min_objects are detected

        self.load_gt()

        self.ap = MeanAveragePrecision(
            iou_thresholds=[0.5],
            class_metrics=False,
            iou_type='bbox',
            box_format='xyxy',
            max_detection_thresholds=[1, 100, 10000],
            backend='faster_coco_eval'
        )

    
    def load_gt(self) -> None:
        """Load ground truth annotations."""

        if isinstance(self.gt_file, (str, Path)):
            dataset = read_json_data(self.gt_file, self.box_format)

        elif isinstance(self.gt_file, pd.DataFrame):
            dataset = self.gt_file

        else:
            raise TypeError("Unsupported dataset file")
    
        # select columns to get data
        columns = ['file_name', 'category_id', 'xmin', 'ymin', 'xmax', 'ymax']
        dataset = dataset[columns]

        gt = {}
        for _case in dataset.file_name.unique():
            boxes = dataset.query('file_name == @_case')[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy()
            labels = dataset.query('file_name == @_case')['category_id'].to_numpy()
            gt[_case] = {'boxes': boxes, 'labels': labels}
        self.gt = gt
        


    @property
    def _metrics(self) -> Dict:
        """Returns the calculated case and aggregate results"""
        return {
            "case": self._case_results,
            "aggregates": self._aggregate_results,
        }  


    def score(self) -> None:
        """Computes case specific and aggregated results"""
        
        # init case specific results
        self._case_results = {}

        # case-level binary labels for the clinical metric: (gt_positive, pred_positive)
        self._clinical_labels = {}

        # threshold-free TP/FP labels pooled across cases for the FROC curve
        self._froc_scores = []
        self._froc_is_tp = []
        self._froc_n_gt = 0
        self._froc_n_images = 0

        for idx, _case in enumerate(self.gt.keys()):
            if _case not in self.preds:
                print('Warning: No prediction for file: ', _case)
                continue

            # get case predictions
            case_preds = self.preds[_case]

            preds_dict = [
                {'boxes': torch.tensor(case_preds['boxes'], dtype=torch.float),
                 'scores': torch.tensor(case_preds['scores'], dtype=torch.float),
                 'labels': torch.tensor(case_preds['labels'], dtype=torch.int)}
            ]

            # get case targets 
            case_targets = self.gt[_case]
            
            target_dict = [
                {'boxes': torch.tensor(case_targets['boxes'], dtype=torch.float),
                 'labels': torch.tensor(case_targets['labels'], dtype=torch.int)}
            ]

            # update ap metrics
            self.ap.update(preds_dict, target_dict)

            # compute scores
            if self.matching == 'iou':
                F1, tp, fp, fn = _F1_score_iou(
                    annos=case_targets['boxes'],
                    boxes=case_preds['boxes'],
                    scores=case_preds['scores'],
                    det_thresh=self.det_thresh,
                    iou_thresh=0.5
                )

            elif self.matching == 'iou_overlapping':
                F1, tp, fp, fn = _F1_score_iou_overlapping(
                    annos=case_targets['boxes'],
                    boxes=case_preds['boxes'],
                    scores=case_preds['scores'],
                    det_thresh=self.det_thresh,
                    iou_thresh=self.iou_thresh
                )
            
            else:
                raise ValueError(f"Unknown matching type: {self.matching}.")

            # threshold-free TP/FP labels for the FROC curve (uses the same
            # matcher / thresholds as the F1 computation, but score-ordered)
            fr_scores, fr_is_tp, fr_n_gt = _match_detections_by_score(
                annos=case_targets['boxes'],
                boxes=case_preds['boxes'],
                scores=case_preds['scores'],
                iou_thresh=self.iou_thresh
            )
            self._froc_scores.append(fr_scores)
            self._froc_is_tp.append(fr_is_tp)
            self._froc_n_gt += fr_n_gt
            self._froc_n_images += 1

            # case-level (clinical) binary labels
            gt_positive = len(_filter_valid_boxes(case_targets['boxes'])) > 0
            n_detected = int((np.asarray(case_preds['scores']) > self.det_thresh).sum())
            pred_positive = n_detected >= self.min_objects
            self._clinical_labels[_case] = (gt_positive, pred_positive)

            self._case_results[_case] = {
                'tp': tp, 'fp': fp, 'fn': fn,
                'gt_positive': gt_positive, 'pred_positive': pred_positive,
            }

        # compute aggregate results
        self._aggregate_results = self.score_aggregates()


    def score_aggregates(self) -> Dict[str, float]:

        # accumulate case specific scores
        tp, fp, fn = 0, 0, 0
        for case, scores in self._case_results.items():
            tp += scores['tp']
            fp += scores['fp']
            fn += scores['fn']

        # init aggregated resutls
        aggregate_results = {}

        eps = 1e-12

        aggregate_results["precision"] = tp / (tp + fp + eps)
        aggregate_results["recall"] = tp / (tp + fn + eps)
        aggregate_results["f1_score"] = (2 * tp) / ((2 * tp) + fp + fn + eps)

        metric_values = self.ap.compute()
        aggregate_results["AP"] = metric_values['map_50'].tolist()

        # threshold-free FROC: sensitivity vs. mean false positives per image.
        all_scores = np.concatenate(self._froc_scores) if self._froc_scores else np.empty(0)
        all_is_tp = np.concatenate(self._froc_is_tp) if self._froc_is_tp else np.empty(0, dtype=bool)
        froc = compute_froc(
            scores=all_scores,
            is_tp=all_is_tp,
            n_gt_total=self._froc_n_gt,
            n_images=self._froc_n_images,
            fp_points=self.froc_fp_points,
            max_fp=self.froc_max_fp,
            n_auc_points=self.froc_auc_points,
        )
        # keep the full curve in memory for plotting; store only the summary in the
        # results dict to avoid bloating the JSON output with per-prediction points
        self._froc_curve = froc
        aggregate_results["froc"] = {
            "froc_score": froc["froc_score"],
            "sensitivity_at": froc["sensitivity_at"],
            "n_gt": froc["n_gt"],
            "n_images": froc["n_images"],
        }

        # case-level clinical metric: was H. pylori detected in the case at all?
        aggregate_results["clinical"] = clinical_case_metrics(self._clinical_labels)

        return aggregate_results


    def save(self):
        if self.output_file is not None:
            with open(self.output_file, "w") as f:
                    f.write(json.dumps(self._metrics, cls=NpEncoder))  
    

    def evaluate(self, verbose: bool=False):
        self.score()
        self.save()

        
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)
    
    def encode(self, obj):
        if isinstance(obj, dict):
            return super(NpEncoder, self).encode(self._convert_keys(obj))
        return super(NpEncoder, self).encode(obj)

    def _convert_keys(self, obj):
        if isinstance(obj, dict):
            new_dict = {}
            for key, value in obj.items():
                if isinstance(key, np.integer):
                    new_key = int(key)
                else:
                    new_key = key
                if isinstance(value, dict):
                    new_dict[new_key] = self._convert_keys(value)
                else:
                    new_dict[new_key] = value
            return new_dict
        return obj