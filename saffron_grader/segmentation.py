"""From-scratch segmentation: colour foreground + morphology + components.

No OpenCV / scikit-image: the foreground mask, 3x3 erosion/dilation and
the two-pass union-find connected-components labelling are all implemented
here with NumPy and plain Python.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def foreground_mask(image: np.ndarray, chroma_thresh: float = 0.10,
                    saturation_excess: float = 30.0) -> np.ndarray:
    """Thread pixels vs. the tray, with the tray colour estimated per image.

    An absolute saturation threshold breaks under warm lighting, where the
    tray itself becomes saturated.  Instead the tray colour is estimated
    as the per-channel median (threads cover a small minority of pixels)
    and a pixel is foreground when its *chromaticity* (RGB normalised by
    its sum, so brightness cancels) differs from the tray chromaticity,
    or its saturation exceeds the tray's own saturation by a margin.
    Red stigma, yellow style and pale pink all sit far from the tray in
    chromaticity under either lighting.
    """
    img = image.astype(float)
    background = np.median(img.reshape(-1, 3), axis=0)
    bg_chroma = background / max(background.sum(), 1.0)
    chroma = img / np.maximum(img.sum(axis=2, keepdims=True), 1.0)
    chroma_dist = np.abs(chroma - bg_chroma).sum(axis=2)
    saturation = img.max(axis=2) - img.min(axis=2)
    bg_saturation = background.max() - background.min()
    luminance = img.mean(axis=2)
    bg_luminance = background.mean()
    return (chroma_dist > chroma_thresh) | (
        (saturation > bg_saturation + saturation_excess)
        & (luminance < 0.92 * bg_luminance)
    )


def _shift(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift a boolean mask by (dr, dc), filling with False."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    r_src = slice(max(0, -dr), h - max(0, dr))
    r_dst = slice(max(0, dr), h - max(0, -dr))
    c_src = slice(max(0, -dc), w - max(0, dc))
    c_dst = slice(max(0, dc), w - max(0, -dc))
    out[r_dst, c_dst] = mask[r_src, c_src]
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    """3x3 binary erosion (all 8 neighbours must be set)."""
    out = mask.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                out &= _shift(mask, dr, dc)
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    """3x3 binary dilation (any of the 8 neighbours set)."""
    out = mask.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                out |= _shift(mask, dr, dc)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    """Erosion then dilation: removes speckle, keeps thread bodies."""
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    """Dilation then erosion: bridges small gaps along a thread."""
    return erode(dilate(mask))


class _UnionFind:
    """Union-find with path compression, written from scratch."""

    def __init__(self):
        self.parent: list[int] = [0]  # label 0 = background, unused

    def new_label(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        lo, hi = min(ra, rb), max(ra, rb)
        self.parent[hi] = lo
        return lo


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Two-pass 8-connectivity labelling. Returns (labels, n_components).

    Labels are contiguous from 1; 0 is background.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    uf = _UnionFind()
    # First pass over foreground pixels only (raster order from argwhere):
    # provisional labels from already-visited neighbours (left, up-left,
    # up, up-right) — sufficient for 8-connectivity.
    fg_rows, fg_cols = np.nonzero(mask)
    for r, c in zip(fg_rows.tolist(), fg_cols.tolist()):
        neighbours = []
        if c > 0 and labels[r, c - 1]:
            neighbours.append(int(labels[r, c - 1]))
        if r > 0:
            if c > 0 and labels[r - 1, c - 1]:
                neighbours.append(int(labels[r - 1, c - 1]))
            if labels[r - 1, c]:
                neighbours.append(int(labels[r - 1, c]))
            if c + 1 < w and labels[r - 1, c + 1]:
                neighbours.append(int(labels[r - 1, c + 1]))
        if not neighbours:
            labels[r, c] = uf.new_label()
        else:
            chosen = min(neighbours)
            labels[r, c] = chosen
            for other in neighbours:
                uf.union(chosen, other)
    # Second pass: resolve roots and renumber contiguously.
    remap: dict[int, int] = {}
    for r, c in zip(fg_rows.tolist(), fg_cols.tolist()):
        root = uf.find(int(labels[r, c]))
        if root not in remap:
            remap[root] = len(remap) + 1
        labels[r, c] = remap[root]
    return labels, len(remap)


@dataclass
class Component:
    """One segmented thread candidate."""

    label: int
    rows: np.ndarray
    cols: np.ndarray

    @property
    def area(self) -> int:
        return int(self.rows.size)

    @property
    def centroid(self) -> tuple[float, float]:
        return float(self.rows.mean()), float(self.cols.mean())


def segment_tray(image: np.ndarray, min_area: int = 55,
                 max_area: int = 1400) -> tuple[np.ndarray, list[Component]]:
    """Full pipeline: foreground -> opening -> closing -> components.

    Components outside ``[min_area, max_area]`` (speckle, detached
    fragments, merged blobs) are dropped.  Returns the label image
    (renumbered to match the kept components) and the component list.
    """
    mask = foreground_mask(image)
    mask = closing(opening(mask))
    labels, n = connected_components(mask)
    components: list[Component] = []
    if n == 0:
        return labels, components
    # Group pixel coordinates by label in one sort.
    flat = labels.ravel()
    fg_idx = np.flatnonzero(flat)
    order = np.argsort(flat[fg_idx], kind="stable")
    sorted_idx = fg_idx[order]
    sorted_labels = flat[sorted_idx]
    boundaries = np.flatnonzero(np.diff(sorted_labels)) + 1
    groups = np.split(sorted_idx, boundaries)
    width = labels.shape[1]
    kept_labels = np.zeros_like(labels)
    for group in groups:
        if not (min_area <= group.size <= max_area):
            continue
        rows = (group // width).astype(int)
        cols = (group % width).astype(int)
        new_label = len(components) + 1
        kept_labels[rows, cols] = new_label
        components.append(Component(label=new_label, rows=rows, cols=cols))
    return kept_labels, components
