"""Synthetic part images: a simulated top-down camera over a dark conveyor belt.

All test and sample images come from here, so the repository carries no third-party datasets.
The generator knows each product's geometry by id; the YAML specs in `products/` describe the same
parts from the inspection side. Everything random derives from the seed, so an image is reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
MM_PER_PX = 0.2  # camera calibration: 5 px per mm
PX_PER_MM = 1.0 / MM_PER_PX

BELT_GREY = 30
PLATE_GREY = 170
SPOT_GREY = 90
SCRATCH_GREY = 110

# Per-seed randomness of the simulated camera and part placement.
MAX_OFFSET_PX = 20.0
MAX_ROTATION_DEG = 3.0
NOISE_SIGMA = 4.0
MAX_LIGHT_GRADIENT = 25.0  # grey levels from the image centre to the brightest/darkest edge
MIN_LIGHT_GRADIENT = 12.0

# Defect geometry.
OVERSIZE_EXTRA_MM = 3.0
UNDERSIZE_LESS_MM = 3.0
SPOT_RADIUS_PX = (3.0, 5.0)
SCRATCH_LENGTH_MM = (12.0, 25.0)
SCRATCH_WIDTH_PX = (1, 2)
DEFECT_EDGE_CLEARANCE_MM = 5.0  # spots and scratches stay this far from the plate edge
DEFECT_HOLE_CLEARANCE_MM = 3.0  # ... and this far from a hole edge
TEMPLATE_MARGIN = 0.4  # template border around a hole, as a fraction of the hole diameter

DEFECT_TYPES = ("oversize", "undersize", "spot", "scratch", "missing_hole", "empty")

# Shapes are drawn on a canvas this many times larger and averaged down, which gives area-accurate
# anti-aliased edges. OpenCV's own anti-aliased fills grow shapes by about half a pixel.
SUPERSAMPLE = 8
_SHIFT = 4  # fractional bits of OpenCV's fixed-point shape coordinates
_FIXED = 1 << _SHIFT


@dataclass(frozen=True)
class ProductGeometry:
    """Plate size and holes of one product, in mm, in the plate's own frame (u along the length)."""

    length_mm: float
    width_mm: float
    hole_diameter_mm: float
    hole_centres_mm: tuple[tuple[float, float], ...]


PRODUCT_GEOMETRY: dict[str, ProductGeometry] = {
    "bracket-a": ProductGeometry(80.0, 50.0, 8.0, ((-25.0, 0.0), (25.0, 0.0))),
    "plate-b": ProductGeometry(60.0, 60.0, 6.0, ((-20.0, -20.0), (20.0, -20.0), (-20.0, 20.0), (20.0, 20.0))),
}


@dataclass(frozen=True)
class GroundTruth:
    """Where the generator put things, in image pixels. Lets tests check checks against the drawing."""

    centre_px: tuple[float, float] | None = None
    angle_deg: float = 0.0
    length_mm: float = 0.0
    width_mm: float = 0.0
    hole_centres_px: tuple[tuple[float, float], ...] = ()
    missing_hole_px: tuple[float, float] | None = None
    spot: tuple[float, float, float] | None = None  # x, y, radius in px
    scratch: tuple[tuple[float, float], tuple[float, float]] | None = None
    scratch_length_mm: float = 0.0


@dataclass(frozen=True)
class SyntheticImage:
    image: np.ndarray
    truth: GroundTruth


class _Canvas:
    """A grey image on which shapes are drawn with sub-pixel accuracy (pixel centres at integers)."""

    def __init__(self, width: int, height: int, grey: int) -> None:
        self.size = (width, height)
        self._big = np.full((height * SUPERSAMPLE, width * SUPERSAMPLE), grey, np.uint8)

    @staticmethod
    def _to_big(value: float) -> float:
        return value * SUPERSAMPLE + (SUPERSAMPLE - 1) / 2

    def _fixed_point(self, point: tuple[float, float]) -> tuple[int, int]:
        return (round(self._to_big(point[0]) * _FIXED), round(self._to_big(point[1]) * _FIXED))

    def fill_polygon(self, points: np.ndarray, grey: int) -> None:
        fixed = np.array([self._fixed_point(p) for p in points], np.int32)
        cv2.fillPoly(self._big, [fixed], grey, shift=_SHIFT)

    def fill_circle(self, centre: tuple[float, float], radius: float, grey: int) -> None:
        cv2.circle(
            self._big, self._fixed_point(centre), round(radius * SUPERSAMPLE * _FIXED), grey, -1, shift=_SHIFT
        )

    def line(self, p1: tuple[float, float], p2: tuple[float, float], width_px: int, grey: int) -> None:
        cv2.line(
            self._big,
            self._fixed_point(p1),
            self._fixed_point(p2),
            grey,
            width_px * SUPERSAMPLE,
            shift=_SHIFT,
        )

    def image(self) -> np.ndarray:
        return cv2.resize(self._big, self.size, interpolation=cv2.INTER_AREA)


def _local_to_image(
    u_mm: float, v_mm: float, centre: tuple[float, float], angle_deg: float
) -> tuple[float, float]:
    """Plate-frame mm to image pixels (rotation by `angle_deg` about the plate centre, y pointing down)."""
    angle = math.radians(angle_deg)
    x = u_mm * PX_PER_MM
    y = v_mm * PX_PER_MM
    return (
        centre[0] + x * math.cos(angle) - y * math.sin(angle),
        centre[1] + x * math.sin(angle) + y * math.cos(angle),
    )


def _camera_effects(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add the linear lighting gradient and sensor noise to a clean render."""
    height, width = clean.shape
    direction = rng.uniform(0.0, 2.0 * math.pi)
    amplitude = rng.uniform(MIN_LIGHT_GRADIENT, MAX_LIGHT_GRADIENT)
    dx, dy = math.cos(direction), math.sin(direction)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    half_extent = 0.5 * (abs(dx) * width + abs(dy) * height)
    ramp = ((xs - width / 2) * dx + (ys - height / 2) * dy) / half_extent
    noisy = clean.astype(np.float32) + amplitude * ramp + rng.normal(0.0, NOISE_SIGMA, clean.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _clear_of_holes(u_mm: float, v_mm: float, geometry: ProductGeometry, extra_mm: float) -> bool:
    needed = geometry.hole_diameter_mm / 2 + DEFECT_HOLE_CLEARANCE_MM + extra_mm
    return all(math.hypot(u_mm - hu, v_mm - hv) >= needed for hu, hv in geometry.hole_centres_mm)


def _inside_interior(u_mm: float, v_mm: float, length_mm: float, width_mm: float, extra_mm: float) -> bool:
    limit = DEFECT_EDGE_CLEARANCE_MM + extra_mm
    return abs(u_mm) <= length_mm / 2 - limit and abs(v_mm) <= width_mm / 2 - limit


def _place_spot(
    rng: np.random.Generator, geometry: ProductGeometry, length_mm: float, width_mm: float
) -> tuple[float, float, float]:
    """Pick a spot centre (plate-frame mm) and radius (px) in the interior, clear of holes."""
    radius_px = rng.uniform(*SPOT_RADIUS_PX)
    radius_mm = radius_px * MM_PER_PX
    for _ in range(1000):
        u = rng.uniform(-length_mm / 2, length_mm / 2)
        v = rng.uniform(-width_mm / 2, width_mm / 2)
        if _inside_interior(u, v, length_mm, width_mm, radius_mm) and _clear_of_holes(
            u, v, geometry, radius_mm
        ):
            return u, v, radius_px
    raise RuntimeError("no free place for a spot on the plate")


def _place_scratch(
    rng: np.random.Generator, geometry: ProductGeometry, length_mm: float, width_mm: float
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Pick scratch end points (plate-frame mm) in the interior, clear of holes, and its length."""
    for _ in range(5000):
        scratch_mm = rng.uniform(*SCRATCH_LENGTH_MM)
        angle = rng.uniform(0.0, math.pi)
        u = rng.uniform(-length_mm / 2, length_mm / 2)
        v = rng.uniform(-width_mm / 2, width_mm / 2)
        du, dv = 0.5 * scratch_mm * math.cos(angle), 0.5 * scratch_mm * math.sin(angle)
        samples = np.linspace(-1.0, 1.0, int(scratch_mm * 2) + 1)
        if all(
            _inside_interior(u + t * du, v + t * dv, length_mm, width_mm, 0.0)
            and _clear_of_holes(u + t * du, v + t * dv, geometry, 0.0)
            for t in samples
        ):
            return (u - du, v - dv), (u + du, v + dv), scratch_mm
    raise RuntimeError("no free place for a scratch on the plate")


def _validate(product_id: str, defects: tuple[str, ...]) -> None:
    if product_id not in PRODUCT_GEOMETRY:
        raise ValueError(f"unknown product {product_id!r}; known: {sorted(PRODUCT_GEOMETRY)}")
    unknown = [d for d in defects if d not in DEFECT_TYPES]
    if unknown:
        raise ValueError(f"unknown defect {unknown[0]!r}; known: {list(DEFECT_TYPES)}")
    if "empty" in defects and len(defects) > 1:
        raise ValueError("'empty' (no part on the belt) cannot be combined with other defects")


def render_part(product_id: str, defects: tuple[str, ...] = (), seed: int = 0) -> SyntheticImage:
    """Render one part (or an empty belt) and report where everything was drawn."""
    defects = tuple(dict.fromkeys(defects))
    _validate(product_id, defects)
    geometry = PRODUCT_GEOMETRY[product_id]

    # Independent streams: the placement and camera randomness do not depend on which defects are
    # drawn, so a defect image differs from the good image of the same seed only by the defect.
    camera_seq, defect_seq = np.random.SeedSequence(seed).spawn(2)
    camera_rng = np.random.default_rng(camera_seq)
    defect_rng = np.random.default_rng(defect_seq)

    centre = (
        IMAGE_WIDTH / 2 + camera_rng.uniform(-MAX_OFFSET_PX, MAX_OFFSET_PX),
        IMAGE_HEIGHT / 2 + camera_rng.uniform(-MAX_OFFSET_PX, MAX_OFFSET_PX),
    )
    angle = camera_rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)

    canvas = _Canvas(IMAGE_WIDTH, IMAGE_HEIGHT, BELT_GREY)
    if "empty" in defects:
        return SyntheticImage(_camera_effects(canvas.image(), camera_rng), GroundTruth())

    length_mm, width_mm = geometry.length_mm, geometry.width_mm
    if "oversize" in defects:
        length_mm += OVERSIZE_EXTRA_MM
    if "undersize" in defects:
        width_mm -= UNDERSIZE_LESS_MM

    plate_box = cv2.boxPoints((centre, (length_mm * PX_PER_MM, width_mm * PX_PER_MM), angle))
    canvas.fill_polygon(plate_box, PLATE_GREY)

    hole_radius_px = geometry.hole_diameter_mm * PX_PER_MM / 2
    drawn_holes: list[tuple[float, float]] = []
    missing_hole = None
    # The last hole is the one left out, a fixed choice so the defect is the same for every seed.
    for index, (hu, hv) in enumerate(geometry.hole_centres_mm):
        hole_px = _local_to_image(hu, hv, centre, angle)
        if "missing_hole" in defects and index == len(geometry.hole_centres_mm) - 1:
            missing_hole = hole_px
            continue
        drawn_holes.append(hole_px)
        canvas.fill_circle(hole_px, hole_radius_px, BELT_GREY)

    spot = None
    if "spot" in defects:
        u, v, radius_px = _place_spot(defect_rng, geometry, length_mm, width_mm)
        x, y = _local_to_image(u, v, centre, angle)
        canvas.fill_circle((x, y), radius_px, SPOT_GREY)
        spot = (x, y, radius_px)

    scratch = None
    scratch_length_mm = 0.0
    if "scratch" in defects:
        (u1, v1), (u2, v2), scratch_length_mm = _place_scratch(defect_rng, geometry, length_mm, width_mm)
        p1 = _local_to_image(u1, v1, centre, angle)
        p2 = _local_to_image(u2, v2, centre, angle)
        width_px = int(defect_rng.integers(SCRATCH_WIDTH_PX[0], SCRATCH_WIDTH_PX[1] + 1))
        canvas.line(p1, p2, width_px, SCRATCH_GREY)
        scratch = (p1, p2)

    truth = GroundTruth(
        centre_px=centre,
        angle_deg=angle,
        length_mm=length_mm,
        width_mm=width_mm,
        hole_centres_px=tuple(drawn_holes),
        missing_hole_px=missing_hole,
        spot=spot,
        scratch=scratch,
        scratch_length_mm=scratch_length_mm,
    )
    return SyntheticImage(_camera_effects(canvas.image(), camera_rng), truth)


def make_part_image(product_id: str, defects: tuple[str, ...] = (), seed: int = 0) -> np.ndarray:
    """A 640 x 480 single-channel image of one part. Deterministic for a given seed."""
    return render_part(product_id, tuple(defects), seed).image


def make_template(product_id: str) -> np.ndarray:
    """A hole template: a dark disk of the product's hole diameter on plate grey, noise-free."""
    _validate(product_id, ())
    diameter_px = PRODUCT_GEOMETRY[product_id].hole_diameter_mm * PX_PER_MM
    size = int(round(diameter_px * (1 + 2 * TEMPLATE_MARGIN)))
    canvas = _Canvas(size, size, PLATE_GREY)
    middle = (size - 1) / 2
    canvas.fill_circle((middle, middle), diameter_px / 2, BELT_GREY)
    return canvas.image()


def make_reference_block(length_mm: float, mm_per_px: float, seed: int = 0) -> np.ndarray:
    """A bright rectangle of known length (twice as long as wide) for calibration."""
    length_px = length_mm / mm_per_px
    width_px = length_px / 2
    if length_px > IMAGE_WIDTH - 2 * MAX_OFFSET_PX - 40 or width_px > IMAGE_HEIGHT - 2 * MAX_OFFSET_PX - 40:
        raise ValueError(f"a {length_mm} mm block at {mm_per_px} mm/px does not fit in the image")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    centre = (
        IMAGE_WIDTH / 2 + rng.uniform(-MAX_OFFSET_PX, MAX_OFFSET_PX),
        IMAGE_HEIGHT / 2 + rng.uniform(-MAX_OFFSET_PX, MAX_OFFSET_PX),
    )
    angle = rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)
    canvas = _Canvas(IMAGE_WIDTH, IMAGE_HEIGHT, BELT_GREY)
    canvas.fill_polygon(cv2.boxPoints((centre, (length_px, width_px), angle)), PLATE_GREY)
    return _camera_effects(canvas.image(), rng)


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise OSError(f"could not write {path}")


def write_samples(out_dir: Path | str = "samples", seed: int = 1) -> list[Path]:
    """Write one good image and one image per part defect for every product, plus an empty belt."""
    out = Path(out_dir)
    written = []
    for product_id in PRODUCT_GEOMETRY:
        for name, defects in [("good", ())] + [(d, (d,)) for d in DEFECT_TYPES if d != "empty"]:
            path = out / f"{product_id}_{name}.png"
            _write_png(path, make_part_image(product_id, defects, seed))
            written.append(path)
    # The empty belt does not depend on the product.
    path = out / "empty.png"
    _write_png(path, make_part_image(next(iter(PRODUCT_GEOMETRY)), ("empty",), seed))
    return [*written, path]


def write_templates(products_dir: Path | str = "products") -> list[Path]:
    """Write each product's hole template to `<products_dir>/templates/<product>_hole.png`."""
    out = Path(products_dir) / "templates"
    written = []
    for product_id in PRODUCT_GEOMETRY:
        path = out / f"{product_id}_hole.png"
        _write_png(path, make_template(product_id))
        written.append(path)
    return written
