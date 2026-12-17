"""A tiny synthetic ROI store in the layout of the published dataset (OME-TIFF stacks, manifest, ROI JSON)."""
import csv
import json

import numpy as np
import pytest
import tifffile

NUM_Z = 8
ROI_W, ROI_H = 600, 520
# slide -> list of (roi_index, x, y) offsets in the slide frame
SLIDES = {'slide_001': [(0, 1000, 2000), (1, 3000, 2600)], 'slide_002': [(0, 500, 500)]}
SLIDE_SIZE = (6000, 5000)
SPLIT_BOXES = {   # ROI-local boxes xyxy per ROI file (all fully inside)
    'slide_001_roi00.ome.tif': [[100, 120, 140, 160], [300, 300, 330, 340]],
    'slide_001_roi01.ome.tif': [],
    'slide_002_roi00.ome.tif': [[50, 60, 90, 100]],
}


def _roi_pixels(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(NUM_Z, ROI_H, ROI_W, 3), dtype=np.uint8)


@pytest.fixture(scope='session')
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp('roi_store')
    pixels, rows = {}, []
    for s, (slide, rois) in enumerate(SLIDES.items()):
        for idx, x, y in rois:
            name = f'{slide}_roi{idx:02d}.ome.tif'
            block = _roi_pixels(10 * s + idx)
            tifffile.imwrite(root / name, block, photometric='rgb', tile=(256, 256), predictor=True, ome=True,
                             compression='zlib', compressionargs={'level': 6},
                             metadata={'axes': 'ZYXS', 'PhysicalSizeX': 0.0913, 'PhysicalSizeY': 0.0913,
                                       'PhysicalSizeZ': 0.37, 'PhysicalSizeXUnit': 'µm',
                                       'PhysicalSizeYUnit': 'µm', 'PhysicalSizeZUnit': 'µm'})
            pixels[name] = block
            rows.append({'roi_file': name, 'source_file': slide, 'roi_index': idx, 'x': x, 'y': y,
                         'width': ROI_W, 'height': ROI_H, 'num_z': NUM_Z,
                         'source_width': SLIDE_SIZE[0], 'source_height': SLIDE_SIZE[1],
                         'resolution_x': 9.13e-08, 'resolution_y': 9.13e-08, 'z_resolution': 3.7e-07, 'sha256': ''})
    with open(root / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ROI-format annotation JSON (as published)
    images, annotations = [], []
    for row in rows:
        images.append({'id': len(images), 'file_name': row['roi_file'], 'width': ROI_W, 'height': ROI_H,
                       'num_z': NUM_Z, 'annotated_area': [[0, 0, ROI_W, ROI_H]], 'source_file': row['source_file'],
                       'source_image_id': int(row['source_file'][-1]), 'roi_index': row['roi_index'],
                       'roi_offset': [row['x'], row['y']]})
    for img in images:
        for box in SPLIT_BOXES[img['file_name']]:
            annotations.append({'id': len(annotations), 'image_id': img['id'], 'category_id': 0, 'bbox': box,
                                'area': 1, 'in_roi': True, 'source_annotation_id': len(annotations),
                                'soft_label': 0.7})
    ann = root / 'annotations.json'
    ann.write_text(json.dumps({'info': {'coordinate_frame': 'roi', 'box_format': 'xyxy'},
                               'categories': [{'id': 0, 'name': 'Hspp'}], 'images': images, 'annotations': annotations}))
    return {'dir': root, 'json': ann, 'pixels': pixels, 'rows': rows}
