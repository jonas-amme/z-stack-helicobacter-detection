"""Reader for the published ROI z-stack store.

The dataset ships every annotated region (ROI) as a tiled, losslessly compressed OME-TIFF
(axes ``ZYXS``, one page per focal plane), plus a ``manifest.csv`` that records where each
crop came from (source slide ID + offset in the slide frame).

``open_scene`` returns a ``ROIScene``:

* ``<img_dir>/<roi>.ome.tif`` exists -> a scene over that single ROI in its own
  (ROI-local) coordinate frame.
* otherwise ``<img_dir>/manifest.csv`` lists crops of ``<slide>`` -> a *virtual slide*:
  the crops are placed at their original offsets, so slide-coordinate boxes, patch
  sampling and predictions work like on the original whole slide. Reads outside the
  stored ROIs are not possible (and not needed: only annotated regions are used).
"""
import csv
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tifffile


MANIFEST_NAME = 'manifest.csv'
ROI_SUFFIX = '.ome.tif'


def read_manifest(img_dir: str | Path) -> Dict[str, List[dict]]:
    """Returns manifest rows grouped by source slide, in ROI-index order."""
    groups: Dict[str, List[dict]] = {}
    with open(Path(img_dir) / MANIFEST_NAME, newline='') as f:
        for row in csv.DictReader(f):
            for key in ('roi_index', 'x', 'y', 'width', 'height', 'num_z', 'source_width', 'source_height'):
                row[key] = int(row[key])
            for key in ('resolution_x', 'resolution_y', 'z_resolution'):
                row[key] = float(row[key])
            groups.setdefault(row['source_file'], []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: r['roi_index'])
    return groups


_MANIFEST_CACHE: Dict[Path, Dict[str, List[dict]]] = {}


def _cached_manifest(img_dir: Path) -> Dict[str, List[dict]]:
    img_dir = img_dir.resolve()
    if img_dir not in _MANIFEST_CACHE:
        _MANIFEST_CACHE[img_dir] = read_manifest(img_dir)
    return _MANIFEST_CACHE[img_dir]


class ROIStack:
    """One cropped z-stack (``ZYXS`` OME-TIFF) with window reads at tile granularity.

    The file handle is opened lazily and re-opened in forked DataLoader workers,
    since a shared handle would share its file position across processes.
    """

    def __init__(self, path: str | Path, offset: Tuple[int, int] = (0, 0)):
        self.path = Path(path)
        self.offset = tuple(offset)
        self._tif = None
        self._pid = None
        tif = self._file()
        series = tif.series[0]
        if series.axes != 'ZYXS':
            raise ValueError(f'{self.path}: expected axes ZYXS, got {series.axes}')
        self.num_z, self.height, self.width, _ = series.shape
        key = tif.pages[0]
        self._tile_h, self._tile_w = key.tilelength, key.tilewidth
        self._tiles_x = -(-self.width // self._tile_w)

    def _file(self) -> tifffile.TiffFile:
        if self._tif is None or self._pid != os.getpid():
            self._tif = tifffile.TiffFile(self.path)
            self._pid = os.getpid()
        return self._tif

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_tif'] = None
        return state

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """(x1, y1, x2, y2) in the frame the stack is placed in."""
        x, y = self.offset
        return x, y, x + self.width, y + self.height

    def contains(self, x: int, y: int, w: int, h: int) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x and y1 <= y and x + w <= x2 and y + h <= y2

    def read(self, x: int, y: int, w: int, h: int, z_start: int, z_end: int) -> np.ndarray:
        """Reads a window in *placed* coordinates. Returns ``(Z, h, w, 3)`` uint8."""
        x -= self.offset[0]
        y -= self.offset[1]
        if not (0 <= x and 0 <= y and x + w <= self.width and y + h <= self.height):
            raise ValueError(f'Window {(x, y, w, h)} outside ROI {self.path.name} of size {(self.width, self.height)}')
        if not (0 <= z_start < z_end <= self.num_z):
            raise ValueError(f'Invalid z range {(z_start, z_end)} for {self.num_z} planes')

        tif = self._file()
        th, tw = self._tile_h, self._tile_w
        tile_ids = [ty * self._tiles_x + tx
                    for ty in range(y // th, (y + h - 1) // th + 1)
                    for tx in range(x // tw, (x + w - 1) // tw + 1)]

        out = np.empty((z_end - z_start, h, w, 3), dtype=np.uint8)
        for z in range(z_start, z_end):
            page = tif.pages[z]
            key = page.keyframe
            segments = tif.filehandle.read_segments(
                [page.dataoffsets[i] for i in tile_ids],
                [page.databytecounts[i] for i in tile_ids],
                indices=tile_ids, sort=True,
            )
            for data, index in segments:
                tile, (_, _, ty, tx, _), _ = key.decode(data, index, jpegtables=key.jpegtables)
                tile = tile[0]
                # overlap of tile [ty, ty+th) x [tx, tx+tw) with the window
                y0, y1 = max(ty, y), min(ty + th, y + h, self.height)
                x0, x1 = max(tx, x), min(tx + tw, x + w, self.width)
                out[z - z_start, y0 - y:y1 - y, x0 - x:x1 - x] = tile[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
        return out


class ROIScene:
    """Z-stack view over one or more ROI stacks placed in a common frame (full resolution only)."""

    def __init__(self, stacks: Sequence[ROIStack], size: Tuple[int, int],
                 resolution: Tuple[float, float] = (0.0, 0.0), z_resolution: float = 0.0, name: str = ''):
        if len({s.num_z for s in stacks}) != 1:
            raise ValueError(f'{name}: ROI stacks have differing numbers of planes')
        self.stacks = list(stacks)
        self.name = name
        self.rect = (0, 0, *size)
        self.resolution = resolution          # pixel size in metres
        self.z_resolution = z_resolution      # plane spacing in metres
        self.num_z_slices = self.stacks[0].num_z

    def read_block(self, rect: Sequence[int], slices: Tuple[int, int]) -> np.ndarray:
        """Reads ``rect = (x, y, w, h)`` for planes ``slices = (z_start, z_end)``; returns ``(Z, h, w, 3)`` uint8."""
        x, y, w, h = (int(v) for v in rect)
        for stack in self.stacks:
            if stack.contains(x, y, w, h):
                return stack.read(x, y, w, h, *slices)
        raise ValueError(f'{self.name}: window {(x, y, w, h)} is not fully inside any stored ROI')


def open_roi_file(path: str | Path) -> ROIScene:
    """Opens one ROI file in its own (ROI-local) coordinate frame."""
    stack = ROIStack(path)
    resolution, z_resolution = _ome_physical_sizes(stack)
    return ROIScene([stack], (stack.width, stack.height), resolution, z_resolution, name=Path(path).name)


def open_virtual_slide(img_dir: str | Path, source_file: str) -> ROIScene:
    """Opens all crops of ``source_file`` placed at their offsets in the original slide frame."""
    img_dir = Path(img_dir)
    rows = _cached_manifest(img_dir).get(source_file)
    if not rows:
        raise FileNotFoundError(f'{source_file} not found in {img_dir} or its {MANIFEST_NAME}')
    stacks = [ROIStack(img_dir / r['roi_file'], (r['x'], r['y'])) for r in rows]
    r = rows[0]
    return ROIScene(stacks, (r['source_width'], r['source_height']),
                    (r['resolution_x'], r['resolution_y']), r['z_resolution'], name=source_file)


def open_scene(path: str | Path) -> ROIScene:
    """Opens an ROI file, or the virtual slide named ``path.name`` listed in ``manifest.csv`` next to it."""
    path = Path(path)
    if path.name.endswith(ROI_SUFFIX):
        return open_roi_file(path)
    if (path.parent / MANIFEST_NAME).exists():
        return open_virtual_slide(path.parent, path.name)
    raise FileNotFoundError(f'Image not found: {path} (no {MANIFEST_NAME} in {path.parent})')


def _ome_physical_sizes(stack: ROIStack) -> Tuple[Tuple[float, float], float]:
    """Pixel size in metres (slideio convention) from the OME-XML, or zeros if absent."""
    import xml.etree.ElementTree as ET
    xml = stack._file().ome_metadata
    if not xml:
        return (0.0, 0.0), 0.0
    pixels = next(el for el in ET.fromstring(xml).iter() if el.tag.endswith('Pixels'))
    um = lambda key: float(pixels.get(key, 0.0)) * 1e-6
    return (um('PhysicalSizeX'), um('PhysicalSizeY')), um('PhysicalSizeZ')
