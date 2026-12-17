"""ROI-coordinate annotation JSONs -> slide-frame JSONs.

The published annotation files are in *ROI format*: one image per cropped ROI file,
``annotated_area == [[0, 0, width, height]]`` and boxes in ROI-local pixel coordinates.
Each image keeps its provenance (``source_file``, ``source_image_id``, ``roi_index``,
``roi_offset``) and each annotation its ``source_annotation_id``.

``roi_to_slide_json`` regroups the ROIs of one slide into a single image with several
``annotated_area`` rectangles and boxes in the slide frame. ``read_json_data`` does that by
default, so patch sampling (slide first, then ROI), per-slide metrics and the image-level
NMS behave exactly as in the original experiments, which ran on whole slides.

Boxes with ``in_roi: false`` cross an ROI border. They are never inside a training patch,
but the evaluation counts them, so they are kept.
"""
import copy
from typing import Dict


ROI_IMAGE_KEYS = ('source_file', 'source_image_id', 'roi_index', 'roi_offset')


def is_roi_json(database: dict) -> bool:
    images = database.get('images') or []
    return bool(images) and all(k in images[0] for k in ROI_IMAGE_KEYS)


def _shift(bbox, dx, dy, box_format: str) -> list:
    """Translates a box by (dx, dy), keeping the input number type."""
    if box_format == 'xyxy':
        return [bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy]
    if box_format == 'xywh':
        return [bbox[0] + dx, bbox[1] + dy, bbox[2], bbox[3]]
    raise ValueError(f'Unsupported box format: {box_format}')


def roi_to_slide_json(database: dict, box_format: str = 'xyxy') -> dict:
    """Rebuilds the slide-format JSON from an ROI-format JSON (inverse of ``slide_to_roi_json``).

    Images are regrouped per source slide in order of first appearance, with
    ``annotated_area`` in ROI-index order; duplicate annotations from overlapping
    ROIs are merged back via ``source_annotation_id``.
    """
    box_format = (database.get('info') or {}).get('box_format', box_format)
    slides: Dict[str, dict] = {}
    roi_images = {}
    for image in database['images']:
        roi_images[image['id']] = image
        slide = slides.get(image['source_file'])
        if slide is None:
            slide = {k: copy.deepcopy(v) for k, v in image.items()
                     if k not in ('id', 'file_name', 'annotated_area', 'width', 'height', 'num_z') + ROI_IMAGE_KEYS}
            slide.update({'id': image['source_image_id'], 'file_name': image['source_file'], '_rois': []})
            slides[image['source_file']] = slide
        x, y = image['roi_offset']
        slide['_rois'].append((image['roi_index'], [x, y, x + image['width'], y + image['height']]))

    images = []
    for slide in slides.values():
        slide['annotated_area'] = [rect for _, rect in sorted(slide.pop('_rois'))]
        images.append(slide)

    annotations, seen = [], set()
    for anno in database['annotations']:
        if anno['source_annotation_id'] in seen:
            continue
        seen.add(anno['source_annotation_id'])
        image = roi_images[anno['image_id']]
        x, y = image['roi_offset']
        slide_anno = {k: copy.deepcopy(v) for k, v in anno.items()
                      if k not in ('id', 'image_id', 'bbox', 'in_roi', 'source_annotation_id')}
        slide_anno.update({
            'id': anno['source_annotation_id'],
            'image_id': image['source_image_id'],
            'bbox': _shift(anno['bbox'], x, y, box_format),
        })
        annotations.append(slide_anno)

    rebuilt = {key: copy.deepcopy(v) for key, v in database.items() if key not in ('images', 'annotations')}
    rebuilt['info'] = {k: v for k, v in (database.get('info') or {}).items() if k not in ('coordinate_frame', 'box_format')}
    rebuilt['images'] = images
    rebuilt['annotations'] = annotations
    return rebuilt
