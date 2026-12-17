import numpy as np
import pytest
import torch

from helicobacter.dataset import read_json_data
from helicobacter.inference import PatchConfig, PatchDataset, PatchInference, default_mode, default_z_range, nms_per_class, predict_images
from helicobacter.factory import ConfigCreator
from helicobacter.metrics import HelicobacterEvaluation, clinical_case_metrics, compute_froc, optimize_threshold

from conftest import ROI_H, ROI_W


class FixedDetector(torch.nn.Module):
    """Reports one box at (10, 10)-(30, 30) of every patch and records the planes it was given."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, images):
        self.seen.append(images[0].shape[0] // 3)
        return [{'boxes': torch.tensor([[10., 10., 30., 30.]]), 'scores': torch.tensor([0.9]),
                 'labels': torch.zeros(1, dtype=torch.int64)} for _ in images]


def test_patch_coordinates_cover_the_annotated_area(store):
    area = [[1000, 2000, 1000 + ROI_W, 2000 + ROI_H]]
    ds = PatchDataset(store['dir'] / 'slide_001', PatchConfig(size=256, overlap=0.3, annotated_area=area), (0, 2))
    xs = sorted({x for x, _ in ds.coords}); ys = sorted({y for _, y in ds.coords})
    assert xs[0] == 1000 and xs[-1] + 256 == 1000 + ROI_W and ys[0] == 2000 and ys[-1] + 256 == 2000 + ROI_H
    patch, x, y = ds[0]
    assert patch.shape == (6, 256, 256) and (x, y) == ds.coords[0]


def test_3d_mode_single_pass_and_image_offset(store):
    df = read_json_data(store['json'])
    model = FixedDetector()
    proc = PatchInference(model, '3d', (2, 5), batch_size=4, nms_thresh=1.0, device='cpu')
    preds = predict_images(proc, df, store['dir'], patch_size=256, overlap=0.3)
    assert set(preds) == {'slide_001', 'slide_002'} and set(model.seen) == {3}
    # nms 1.0 keeps one box per patch, shifted by the patch position (slide frame)
    boxes = preds['slide_002']['boxes']
    assert boxes[:, 0].min() == 500 + 10 and boxes[:, 2].max() <= 500 + ROI_W


def test_2d_mode_runs_every_plane_and_merges(store):
    df = read_json_data(store['json'])
    model = FixedDetector()
    proc = PatchInference(model, '2d', (2, 5), batch_size=4, nms_thresh=0.5, device='cpu')
    preds = predict_images(proc, df, store['dir'], patch_size=256, overlap=0.3)
    assert set(model.seen) == {1}
    # identical boxes of the 3 planes collapse into one
    n_patches = len(PatchDataset(store['dir'] / 'slide_002', PatchConfig(256, 0.3, [[500, 500, 500 + ROI_W, 500 + ROI_H]]), (0, 1)))
    assert len(preds['slide_002']['boxes']) <= n_patches


def test_default_mode_and_z_range():
    zcfg = ConfigCreator.create(dict(model_name='t', backbone='resnet18', checkpoint='', det_thresh=.1, num_classes=1,
                                     extra_blocks=False, detector='ZStackFCOS', num_z_slices=7,
                                     backbone_type='attention_fusion', fusion_type='cross_attention', head_type='standard'))
    fcfg = ConfigCreator.create(dict(model_name='t', backbone='resnet18', checkpoint='', det_thresh=.1, num_classes=1,
                                     extra_blocks=False, detector='FCOS'))
    assert default_mode(zcfg) == '3d' and default_mode(fcfg) == '2d'
    assert default_z_range(zcfg, 16, '3d') == (13, 20)            # the window the a4 models were trained / evaluated on
    assert default_z_range(fcfg, 16, '2d') == (16, 17)
    with pytest.raises(ValueError):
        default_z_range(fcfg, 16, '3d')


def test_nms_per_class():
    boxes = torch.tensor([[0., 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    labels = torch.tensor([0, 0, 1])
    b, s, l = nms_per_class(boxes, scores, labels, 0.5)
    assert sorted(s.tolist()) == [pytest.approx(0.7), pytest.approx(0.9)] and sorted(l.tolist()) == [0, 1]
    assert nms_per_class(boxes[:0], scores[:0], labels[:0], 0.5)[0].shape == (0, 4)


def _preds(boxes, scores):
    return {'boxes': np.array(boxes, dtype=float).reshape(-1, 4), 'scores': np.array(scores, dtype=float),
            'labels': np.zeros(len(scores), dtype=int)}


def test_evaluation_scores_and_threshold_optimisation(store):
    df = read_json_data(store['json'])
    # slide_001: both GT boxes found plus one false positive; slide_002: GT box missed (only a distant, low-score box)
    preds = {'slide_001': _preds([[1100, 2120, 1140, 2160], [1300, 2300, 1330, 2340], [5000, 4000, 5040, 4040]], [0.9, 0.8, 0.6]),
             'slide_002': _preds([[5500, 4500, 5540, 4540]], [0.06])}
    ev = HelicobacterEvaluation(json_file=df, preds=preds, det_thresh=0.5)
    ev.evaluate()
    agg = ev._metrics['aggregates']
    assert (ev._case_results['slide_001']['tp'], ev._case_results['slide_001']['fp']) == (2, 1)
    assert ev._case_results['slide_002']['fn'] == 1
    assert agg['precision'] == pytest.approx(2 / 3, abs=1e-6) and agg['recall'] == pytest.approx(2 / 3, abs=1e-6)
    thr, f1, _, _ = optimize_threshold(df, preds, min_thresh=0.05)
    assert 0.6 <= thr < 0.8 and f1 == pytest.approx(0.8)         # dropping the FP (score 0.6) is best


def test_froc_and_clinical_metrics():
    froc = compute_froc(np.array([0.9, 0.8, 0.7]), np.array([True, False, True]), n_gt_total=2, n_images=1)
    assert froc['sensitivity'][-1] == pytest.approx(1.0) and froc['fppi'][-1] == pytest.approx(1.0)
    c = clinical_case_metrics({'a': (True, True), 'b': (True, False), 'c': (False, False), 'd': (False, True)})
    assert (c['tp'], c['fn'], c['tn'], c['fp']) == (1, 1, 1, 1) and c['sensitivity'] == pytest.approx(0.5)
