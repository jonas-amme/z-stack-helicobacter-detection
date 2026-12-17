import dataclasses

import pytest
import torch

from helicobacter.factory import ConfigCreator, ModelFactory, ZStackFCOS_Config
from export_model import export_model

BASE = dict(model_name='t', backbone='resnet18', checkpoint='', det_thresh=0.05, num_classes=1,
            extra_blocks=False, weights=None, returned_layers=[1, 2], patch_size=256)
Z = 3
CONFIGS = {
    'ZStackFCOS': dict(detector='ZStackFCOS', num_z_slices=Z, backbone_type='attention_fusion',
                       fusion_type='cross_attention', head_type='standard'),
    'ZStackFCOS-3dstem': dict(detector='ZStackFCOS', num_z_slices=Z, backbone_type='3d_stem',
                              fusion_type='spatial_channel', head_type='soft', matcher='atss'),
    'ZStackFCOS-simota': dict(detector='ZStackFCOS', num_z_slices=Z, backbone_type='attention_fusion',
                              fusion_type='spatial_channel', head_type='qfl', matcher='simota'),
    'ZStackRTDETR': dict(detector='ZStackRTDETR', num_z_slices=Z, backbone_type='attention_fusion',
                         fusion_type='cross_attention', num_queries=20, num_decoder_layers=2),
    'FCOS': dict(detector='FCOS'),
}


def _config(key):
    return ConfigCreator.create({**BASE, **CONFIGS[key]})


def _batch(key, n=2):
    ch = 3 * (Z if CONFIGS[key]['detector'] != 'FCOS' else 1)
    images = [torch.rand(ch, 256, 256) for _ in range(n)]
    targets = [{'boxes': torch.tensor([[40., 50., 80., 90.], [120., 130., 150., 170.]]),
                'labels': torch.zeros(2, dtype=torch.int64), 'soft_labels': torch.tensor([1.0, 0.6])}
               for _ in range(n)]
    return images, targets


@pytest.mark.parametrize('key', list(CONFIGS))
def test_forward_train_and_eval(key):
    torch.manual_seed(0)
    model = ModelFactory.build(_config(key))
    images, targets = _batch(key)
    model.train()
    losses = model(images, targets)
    assert losses and all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    model.eval()
    with torch.no_grad():
        dets = model(images)
    assert len(dets) == 2 and set(dets[0]) == {'boxes', 'scores', 'labels'}


@pytest.mark.parametrize('key', ['ZStackFCOS', 'ZStackRTDETR', 'FCOS'])
def test_export_and_load_roundtrip(key, tmp_path):
    torch.manual_seed(0)
    config = _config(key)
    module = ModelFactory.create(config)
    ckpt = tmp_path / 'raw.ckpt'
    torch.save({'state_dict': module.state_dict(), 'epoch': 3}, ckpt)    # Lightning-style checkpoint
    config.checkpoint = str(ckpt)
    config.save(tmp_path / f'{config.detector}_t.yaml')

    yaml_path = export_model(tmp_path / f'{config.detector}_t.yaml', tmp_path / 'exported', name='m')
    loaded = ConfigCreator.load(yaml_path)
    assert loaded.checkpoint == 'm.ckpt'                      # relative to the YAML
    model = ModelFactory.load(loaded)
    for (name, a), (_, b) in zip(module.state_dict().items(), model.state_dict().items()):
        assert torch.equal(a, b), name


def test_load_rejects_mismatching_checkpoint(tmp_path):
    config = _config('ZStackFCOS')
    other = dataclasses.replace(config, fusion_type='spatial_channel')          # different fusion modules
    torch.save({'state_dict': ModelFactory.create(other).state_dict()}, tmp_path / 'w.ckpt')
    config.checkpoint = str(tmp_path / 'w.ckpt')
    with pytest.raises(RuntimeError, match='does not match'):
        ModelFactory.load(config)
    ModelFactory.load(config, strict=False)       # explicit opt-out still works


def test_config_roundtrip_and_checkpoint_resolution(tmp_path):
    config = ConfigCreator.create({**BASE, **CONFIGS['ZStackFCOS'], 'checkpoint': '/some/other/machine/run/w.ckpt'})
    path = tmp_path / 'ZStackFCOS_t.yaml'
    config.save(path)
    loaded = ConfigCreator.load(path)
    assert isinstance(loaded, ZStackFCOS_Config) and dataclasses.asdict(loaded) == dataclasses.asdict(config)
    with pytest.raises(FileNotFoundError):
        loaded.checkpoint_path()
    (tmp_path / 'w.ckpt').write_bytes(b'')                    # an absolute path from elsewhere falls back to the file name
    assert loaded.checkpoint_path() == tmp_path / 'w.ckpt'
