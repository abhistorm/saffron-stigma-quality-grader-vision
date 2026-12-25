"""Per-thread feature extraction from a segmented component.

Features are deliberately mostly *ratios* (channel ratios, colour-class
fractions, shape ratios) so that a global lighting change moves them far
less than it moves absolute RGB thresholds — that contrast is exactly what
the lighting-shift experiment measures against the colour-rule baseline.
"""

from __future__ import annotations

import numpy as np

from .segmentation import Component

FEATURE_NAMES = [
    "log_area",
    "length_est",        # PCA major-axis length estimate, px
    "width_est",         # area / length_est
    "elongation",        # sqrt(lambda1 / lambda2)
    "curvature_ratio",   # lambda2 / lambda1 (bent threads score higher)
    "extent",            # area / bounding-box area
    "perimeter_ratio",   # perimeter^2 / area (frayed threads score higher)
    "yellow_fraction",   # fraction of pixels classified yellow style
    "red_fraction",      # fraction classified deep red stigma
    "pale_fraction",     # fraction classified pale pink
    "mean_redness",      # mean (R - (G+B)/2) / 255
    "mean_yellowness",   # mean (G-B)/R: high only for yellow style
    "redness_p10",       # low-end redness (style end of the thread)
    "mean_saturation",   # mean (max-min) / 255
    "std_redness",
    "redness_p90",       # near-tip redness (robust to yellow base)
    "yellow_run_ratio",  # yellow pixels concentrated at one end?
    "mean_luminance",
]
N_FEATURES = len(FEATURE_NAMES)


def classify_pixels(pixels: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean colour-class masks for an (N, 3) float pixel array.

    Classes are defined on channel ratios first, absolutes second, so
    they degrade gracefully (not perfectly) under the lighting shift.
    """
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    # (G-B)/R separates yellow style (~0.58) from red stigma (~-0.06) and
    # pale pink (~0.06), and is nearly invariant to the gamma in the
    # lighting shift, unlike a plain G/R ratio.
    yellowness = (g - b) / np.maximum(r, 1.0)
    redness_ratio = (r - 0.5 * (g + b)) / np.maximum(r, 1.0)
    yellow = (yellowness > 0.28) & (r > 90)
    red = (~yellow) & (redness_ratio > 0.55)
    pale = (~yellow) & (~red)
    return {"yellow": yellow, "red": red, "pale": pale}


def _perimeter(rows: np.ndarray, cols: np.ndarray, shape) -> int:
    """Count component pixels with a 4-neighbour outside the component."""
    mask = np.zeros(shape, dtype=bool)
    mask[rows, cols] = True
    interior = (
        np.roll(mask, 1, 0) & np.roll(mask, -1, 0)
        & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    )
    return int((mask & ~interior).sum())


def estimate_background(image: np.ndarray) -> np.ndarray:
    """Tray colour as the per-channel median (threads are a minority)."""
    return np.median(image.reshape(-1, 3).astype(float), axis=0)


def white_balance(pixels: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Grey-world colour constancy: divide out the tray (illuminant) tint.

    Under warm light both tray and threads gain the same per-channel
    multiplier; dividing thread pixels by the tray colour (rescaled to
    the tray's mean brightness) approximately inverts that multiplier,
    so colour features mean the same thing under either lamp.  Gamma
    and channel clipping are not invertible, so the correction is
    approximate — the lighting-shift slice measures how approximate.
    """
    # Rescale to a fixed reference brightness, not the (shifted) tray mean,
    # so absolute-brightness features also survive a dimmer lamp.
    gains = 216.0 / np.maximum(background, 1.0)
    return np.clip(pixels * gains, 0, 255)


def extract_features(image: np.ndarray, comp: Component,
                     background: np.ndarray | None = None) -> np.ndarray:
    """Feature vector (length ``N_FEATURES``) for one component."""
    if background is None:
        background = estimate_background(image)
    pixels = white_balance(image[comp.rows, comp.cols].astype(float),
                           background)
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    area = comp.area

    # --- shape via PCA of pixel coordinates (from scratch) ---
    coords = np.stack([comp.rows, comp.cols], axis=1).astype(float)
    centred = coords - coords.mean(axis=0)
    cov = (centred.T @ centred) / max(area, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lam2, lam1 = float(max(eigvals[0], 1e-9)), float(max(eigvals[1], 1e-9))
    # Uniform segment of length L has variance L^2/12 along its axis.
    length_est = float(np.sqrt(12.0 * lam1))
    width_est = area / max(length_est, 1.0)
    elongation = float(np.sqrt(lam1 / lam2))
    curvature_ratio = lam2 / lam1

    bbox_h = comp.rows.max() - comp.rows.min() + 1
    bbox_w = comp.cols.max() - comp.cols.min() + 1
    extent = area / float(bbox_h * bbox_w)
    perimeter = _perimeter(comp.rows, comp.cols, image.shape[:2])
    perimeter_ratio = (perimeter**2) / max(area, 1)

    # --- colour ---
    classes = classify_pixels(pixels)
    yellow_fraction = float(classes["yellow"].mean())
    red_fraction = float(classes["red"].mean())
    pale_fraction = float(classes["pale"].mean())
    redness = (r - 0.5 * (g + b)) / 255.0
    saturation = (pixels.max(axis=1) - pixels.min(axis=1)) / 255.0

    # Are yellow pixels concentrated at one end of the major axis (a real
    # style base) rather than scattered?  Project onto the major axis and
    # compare the yellow centroid position with the overall spread.
    major = eigvecs[:, 1]
    proj = centred @ major
    spread = proj.max() - proj.min()
    if classes["yellow"].sum() >= 3 and spread > 1:
        yellow_pos = (proj[classes["yellow"]].mean() - proj.min()) / spread
        yellow_run_ratio = float(abs(yellow_pos - 0.5) * 2.0)
    else:
        yellow_run_ratio = 0.0

    return np.array([
        np.log(area),
        length_est,
        width_est,
        elongation,
        curvature_ratio,
        extent,
        perimeter_ratio,
        yellow_fraction,
        red_fraction,
        pale_fraction,
        float(redness.mean()),
        float(((g - b) / np.maximum(r, 1.0)).mean()),
        float(np.percentile(redness, 10)),
        float(saturation.mean()),
        float(redness.std()),
        float(np.percentile(redness, 90)),
        yellow_run_ratio,
        float(pixels.mean() / 255.0),
    ], dtype=float)


def extract_all(image: np.ndarray, components: list[Component]) -> np.ndarray:
    """Stack feature vectors for a tray's components (shape (n, F))."""
    if not components:
        return np.zeros((0, N_FEATURES))
    background = estimate_background(image)
    return np.stack([extract_features(image, c, background)
                     for c in components])
