import numpy as np
import pytest

from helicobacter.dataset import DetectionDataset, ZStackDetectionDataset, read_json_data
from helicobacter.roi_store import open_scene

from conftest import NUM_Z, ROI_H, ROI_W, SLIDES


def test_roi_file_reads_are_bit_exact(store):
    name = 'slide_001_roi00.ome.tif'
    scene = open_scene(store['dir'] / name)
    assert scene.num_z_slices == NUM_Z
    # windows that are not aligned to the 256 px tiles, incl. the last row/column
    for x, y, w, h in [(0, 0, 100, 100), (250, 250, 300, 200), (ROI_W - 77, ROI_H - 33, 77, 33)]:
        block = scene.read_block((x, y, w, h), slices=(2, 5))
        assert block.shape == (3, h, w, 3)
        assert np.array_equal(block, store['pixels'][name][2:5, y:y + h, x:x + w])


def test_ome_metadata_pixel_sizes(store):
    scene = open_scene(store['dir'] / 'slide_001_roi00.ome.tif')
    assert scene.resolution[0] == pytest.approx(9.13e-08, rel=1e-3)
    assert scene.z_resolution == pytest.approx(3.7e-07, rel=1e-3)


def test_virtual_slide_places_rois_at_their_offsets(store):
    scene = open_scene(store['dir'] / 'slide_001')      # not a file: assembled from the manifest
    (_, x0, y0), (_, x1, y1) = SLIDES['slide_001']
    block = scene.read_block((x1 + 10, y1 + 20, 64, 64), slices=(0, 1))
    assert np.array_equal(block[0], store['pixels']['slide_001_roi01.ome.tif'][0, 20:84, 10:74])
    with pytest.raises(ValueError):          # outside every stored ROI
        scene.read_block((0, 0, 64, 64), slices=(0, 1))
    with pytest.raises(FileNotFoundError):
        open_scene(store['dir'] / 'slide_999')


def test_read_json_regroups_rois_into_slide_frame(store):
    df = read_json_data(store['json'])
    assert sorted(df.file_name.unique()) == ['slide_001', 'slide_002']
    s1 = df[df.file_name == 'slide_001'].iloc[0]
    assert s1.annotated_area == [[1000, 2000, 1000 + ROI_W, 2000 + ROI_H], [3000, 2600, 3000 + ROI_W, 2600 + ROI_H]]
    boxes = df[df.file_name == 'slide_001'][['xmin', 'ymin', 'xmax', 'ymax']].to_numpy()
    assert boxes.tolist() == [[1100, 2120, 1140, 2160], [1300, 2300, 1330, 2340]]
    # ROI coordinates are kept on request
    assert sorted(read_json_data(store['json'], group_rois=False).file_name.unique())[0].startswith('slide_001_roi')


def test_zstack_dataset_sample(store):
    ds = ZStackDetectionDataset(store['dir'], store['json'], sample_slides='continuous', sample_coords='continuous',
                                z_slice_count=3, default_center_slice=4, patch_size=256, use_soft_labels=True)
    assert len(ds) > 0
    img, target = ds[0]
    assert img.shape == (9, 256, 256) and img.dtype.is_floating_point
    assert target['boxes'].shape[1] == 4 and target['soft_labels'].shape == target['labels'].shape
    assert np.allclose(target['soft_labels'].numpy(), 0.7)
    # the 3 planes are the window centred on plane 4: planes 3..5, in order
    scene = open_scene(store['dir'] / ds.samples[0]['file'])
    x, y = ds.samples[0]['coords']
    ref = scene.read_block((x, y, 256, 256), slices=(3, 6)) / 255.
    assert np.allclose(img.numpy().reshape(3, 3, 256, 256).transpose(0, 2, 3, 1), ref, atol=1e-6)


def test_2d_dataset_sample_and_soft_label_switch(store):
    ds = DetectionDataset(store['dir'], store['json'], sample_slides='random', sample_coords='random',
                          sample_slices='default', default_frame=5, num_samples=6, patch_size=256)
    assert len(ds) == 6
    img, target = ds[0]
    assert img.shape == (3, 256, 256)
    assert all(v == 1.0 for v in target['soft_labels'].tolist())     # hard labels unless use_soft_labels
