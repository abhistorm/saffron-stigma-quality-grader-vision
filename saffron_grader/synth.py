"""Procedural synthetic saffron-tray renderer.

Honesty note: every image in this project is *synthetic*.  Threads are
drawn as curved, tapered strokes on a light tray.  A thread runs from its
yellow style (base) to its deep-red stigma (tip); the fraction of the
thread that is yellow, how pale the red is, the thread length and whether
it is broken jointly determine its quality grade.  No real saffron
photograph is used anywhere, and no metric here transfers to real saffron
without validation on real images.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRADE_NAMES = ["Grade I", "Grade II", "Grade III", "Reject"]
N_GRADES = len(GRADE_NAMES)
IMAGE_SIZE = 256
GRID = 4  # 4 x 4 = 16 threads per tray, one per jittered cell

# Grade-conditional latent-parameter ranges.  Ranges deliberately overlap
# between neighbouring grades so grading is a genuine inference problem
# rather than a lookup of a single parameter.
#   yellow: fraction of thread length that is yellow style
#   pale:   0 = deep crimson stigma, 1 = washed-out pink
#   length: thread length in pixels
#   broken: probability the thread is a short broken fragment
GRADE_PARAMS = {
    0: dict(yellow=(0.00, 0.09), pale=(0.00, 0.18), length=(50, 60), broken=0.04),
    1: dict(yellow=(0.05, 0.24), pale=(0.08, 0.38), length=(45, 58), broken=0.10),
    2: dict(yellow=(0.16, 0.44), pale=(0.28, 0.62), length=(38, 54), broken=0.28),
    3: dict(yellow=(0.32, 0.68), pale=(0.48, 0.88), length=(26, 46), broken=0.62),
}
# Roughly balanced grades with a realistic tilt towards the middle.
GRADE_PRIORS = np.array([0.27, 0.30, 0.26, 0.17])


@dataclass
class ThreadSpec:
    """Ground-truth description of one rendered thread."""

    grade: int
    yellow_fraction: float
    paleness: float
    length: float
    broken: bool
    centroid: tuple[float, float]  # (row, col) of the centreline midpoint
    angle: float


@dataclass
class Tray:
    """One rendered tray image plus its ground truth."""

    image: np.ndarray  # uint8, shape (H, W, 3)
    instance_mask: np.ndarray  # int32, 0 = background, k = thread k-1
    threads: list[ThreadSpec] = field(default_factory=list)
    tray_id: int = 0

    @property
    def grades(self) -> np.ndarray:
        return np.array([t.grade for t in self.threads], dtype=int)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a * (1.0 - t) + b * t


def sample_thread_params(rng: np.random.Generator, grade: int) -> dict:
    """Sample latent parameters for a thread of the given grade."""
    p = GRADE_PARAMS[grade]
    broken = bool(rng.random() < p["broken"])
    length = float(rng.uniform(*p["length"]))
    if broken:
        length *= float(rng.uniform(0.55, 0.8))
    return dict(
        grade=int(grade),
        yellow_fraction=float(rng.uniform(*p["yellow"])),
        paleness=float(rng.uniform(*p["pale"])),
        length=length,
        broken=broken,
    )


_DISK_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _disk_offsets(radius_key: int):
    """Cached (dr, dc) offsets for a disk of radius ``radius_key / 4``."""
    if radius_key not in _DISK_CACHE:
        radius = radius_key / 4.0
        r = int(np.ceil(radius))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        inside = yy**2 + xx**2 <= radius**2
        _DISK_CACHE[radius_key] = (yy[inside], xx[inside])
    return _DISK_CACHE[radius_key]


def _stamp_disk(image, mask, row, col, radius, colour, thread_id):
    """Stamp a filled disk of ``colour`` (and instance id) into the tray."""
    h, w = mask.shape
    dr, dc = _disk_offsets(int(round(radius * 4)))
    rows, cols = row + dr, col + dc
    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    rows, cols = rows[valid], cols[valid]
    if rows.size == 0:
        return
    image[rows, cols] = colour
    if thread_id is not None:
        mask[rows, cols] = thread_id


def _draw_thread(image, mask, rng, spec_params, centre, thread_id):
    """Draw one curved, tapered thread; return its ThreadSpec."""
    angle = float(rng.uniform(0, 2 * np.pi))
    length = spec_params["length"]
    direction = np.array([np.sin(angle), np.cos(angle)])  # (row, col)
    normal = np.array([direction[1], -direction[0]])
    start = np.array(centre, dtype=float) - direction * (length / 2.0)
    end = np.array(centre, dtype=float) + direction * (length / 2.0)
    curvature = float(rng.uniform(-9, 9))
    control = np.array(centre, dtype=float) + normal * curvature

    # Per-thread base colours with jitter.
    deep_red = np.array([168, 20, 30], dtype=float) + rng.normal(0, 9, 3)
    pale_red = np.array([219, 138, 126], dtype=float) + rng.normal(0, 7, 3)
    red = _lerp(deep_red, pale_red, spec_params["paleness"])
    yellow = np.array([233, 179, 45], dtype=float) + rng.normal(0, 8, 3)
    cream = np.array([240, 214, 150], dtype=float)
    yellow = _lerp(yellow, cream, 0.45 * spec_params["paleness"])
    base_width = float(rng.uniform(2.0, 2.7))

    steps = max(24, int(length * 1.6))
    centroid_acc = np.zeros(2)
    for i in range(steps + 1):
        t = i / steps  # 0 = style base (yellow), 1 = stigma tip (red)
        point = (
            (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t**2 * end
        )
        centroid_acc += point
        # Width: thin style, flared stigma tip, tapered ends, frayed if broken.
        width = base_width * (0.62 + 0.75 * t)
        width *= 0.55 + 0.45 * np.sin(np.pi * min(max(t, 0.02), 0.98)) ** 0.35
        if spec_params["broken"]:
            width *= float(rng.uniform(0.75, 1.15))
        if t < spec_params["yellow_fraction"]:
            # Soft transition near the style/stigma boundary.
            blend = np.clip((spec_params["yellow_fraction"] - t) / 0.05, 0, 1)
            colour = _lerp(red, yellow, float(blend))
        else:
            colour = red.copy()
        colour = colour + rng.normal(0, 4.5, 3)
        row, col = int(round(point[0])), int(round(point[1]))
        # Darker rim first, then the body, for a slight shaded edge.
        _stamp_disk(image, mask, row, col, width + 0.7, colour * 0.72, thread_id)
        _stamp_disk(image, mask, row, col, width, colour, thread_id)

    if spec_params["broken"] and rng.random() < 0.55:
        # A small detached fragment nearby (realistic debris; the area
        # filter in segmentation is expected to reject most of these).
        frag_centre = end + direction * rng.uniform(6, 11) + normal * rng.uniform(-4, 4)
        for i in range(7):
            point = frag_centre + direction * (i - 3) * 1.4
            _stamp_disk(
                image, mask, int(round(point[0])), int(round(point[1])),
                base_width * 0.8, red * 0.95, None,
            )

    centroid = centroid_acc / (steps + 1)
    return ThreadSpec(
        grade=spec_params["grade"],
        yellow_fraction=spec_params["yellow_fraction"],
        paleness=spec_params["paleness"],
        length=length,
        broken=spec_params["broken"],
        centroid=(float(centroid[0]), float(centroid[1])),
        angle=angle,
    )


def render_tray(rng: np.random.Generator, tray_id: int = 0,
                size: int = IMAGE_SIZE, grid: int = GRID) -> Tray:
    """Render one tray with ``grid * grid`` threads, one per jittered cell."""
    # Light neutral tray with a per-tray tint, gradient and grain.
    tint = rng.normal(0, 5, 3)
    base = np.array([224, 218, 205], dtype=float) + tint
    yy, xx = np.mgrid[0:size, 0:size]
    gradient = ((xx + yy) / (2 * size) - 0.5) * rng.uniform(-14, 14)
    image = np.ones((size, size, 3), dtype=float) * base
    image += gradient[:, :, None]
    image += rng.normal(0, 3.6, (size, size, 1))
    # Sparse darker speckles (dust / tray texture).
    speckle = rng.random((size, size)) < 0.0015
    image[speckle] *= 0.82
    image = np.clip(image, 0, 255)
    mask = np.zeros((size, size), dtype=np.int32)

    cell = size / grid
    threads: list[ThreadSpec] = []
    order = [(r, c) for r in range(grid) for c in range(grid)]
    rng.shuffle(order)
    for idx, (gr, gc) in enumerate(order):
        centre = (
            (gr + 0.5) * cell + rng.uniform(-7, 7),
            (gc + 0.5) * cell + rng.uniform(-7, 7),
        )
        grade = int(rng.choice(N_GRADES, p=GRADE_PRIORS))
        params = sample_thread_params(rng, grade)
        spec = _draw_thread(image, mask, rng, params, centre, idx + 1)
        threads.append(spec)

    return Tray(
        image=np.clip(image, 0, 255).astype(np.uint8),
        instance_mask=mask,
        threads=threads,
        tray_id=tray_id,
    )


def generate_trays(n_trays: int, seed: int, start_id: int = 0) -> list[Tray]:
    """Generate ``n_trays`` trays from a single seeded RNG stream."""
    rng = np.random.default_rng(seed)
    return [render_tray(rng, tray_id=start_id + i) for i in range(n_trays)]


def apply_lighting_shift(image: np.ndarray,
                         gains=(1.14, 0.93, 0.74),
                         gamma: float = 1.18,
                         brightness: float = -14.0) -> np.ndarray:
    """Warm, dimmer lighting: per-channel gains + gamma + offset.

    This is the distribution-shift slice: the same physical threads seen
    under a tungsten-like lamp instead of the neutral training light.
    """
    img = image.astype(float) / 255.0
    img = np.clip(img, 0, 1) ** gamma
    img = img * np.array(gains, dtype=float) * 255.0 + brightness
    return np.clip(img, 0, 255).astype(np.uint8)


def shifted_tray(tray: Tray) -> Tray:
    """Copy of a tray under the lighting shift (same ground truth)."""
    return Tray(
        image=apply_lighting_shift(tray.image),
        instance_mask=tray.instance_mask.copy(),
        threads=list(tray.threads),
        tray_id=tray.tray_id,
    )
