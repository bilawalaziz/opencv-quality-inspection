"""Part dimensions and calibration (SPEC 4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from qcinspect.vision.part import PartSegmentation
from qcinspect.vision.preprocess import (
    class_contrast,
    gaussian_blur,
    morph_close,
    morph_open,
    otsu_threshold,
    to_gray,
)
from qcinspect.vision.results import CheckResult

CHECK_NAME = "dimensions"


@dataclass(frozen=True)
class RectMeasurement:
    length_px: float  # longer side
    width_px: float  # shorter side
    angle_deg: float  # tilt of the long side against the image x axis, in [-45, 45)
    box_points: np.ndarray  # the four corners, for drawing


def min_area_rect(contour: np.ndarray) -> RectMeasurement:
    """Rotated bounding box of a contour (`cv2.minAreaRect`), so a slightly rotated part is measured
    along its own axes. Sides are sorted into length >= width.

    The contour runs through the centres of the outermost boundary pixels. For a part tilted by a
    degree or two this puts the box within a third of a pixel of the true size (0.07 mm at
    0.2 mm/px); an exactly axis-aligned part (0 or 90 degrees) reads one pixel (0.2 mm) short, for
    example 199 x 49 px for a 200 x 50 px block, well inside the tolerances of the product specs.
    """
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    if h > w:
        w, h, angle = h, w, angle + 90.0
    # A rectangle looks the same after a quarter turn: report the tilt as the smallest equivalent angle.
    angle = (angle + 45.0) % 90.0 - 45.0
    box = cv2.boxPoints(((cx, cy), (w, h), angle))
    return RectMeasurement(w, h, float(angle), box)


def dimensions(part: PartSegmentation, spec: Any) -> CheckResult:
    """Measure length and width from the part contour and compare them with the spec tolerances."""
    rect = min_area_rect(part.contour)
    mm_per_px = spec.calibration.mm_per_px
    length_mm = rect.length_px * mm_per_px
    width_mm = rect.width_px * mm_per_px
    wanted = spec.dimensions
    length_dev = length_mm - wanted.length_mm.nominal
    width_dev = width_mm - wanted.width_mm.nominal

    problems = []
    for name, measured, dev, target in (
        ("length", length_mm, length_dev, wanted.length_mm),
        ("width", width_mm, width_dev, wanted.width_mm),
    ):
        if abs(dev) > target.tolerance:
            problems.append(
                f"{name} {measured:.2f} mm, expected {target.nominal:.2f} +/- {target.tolerance:.2f} mm"
            )

    measurements = {
        "length_mm": round(length_mm, 2),
        "width_mm": round(width_mm, 2),
        "angle_deg": round(rect.angle_deg, 2),
        "length_dev_mm": round(length_dev, 2),
        "width_dev_mm": round(width_dev, 2),
    }
    if problems:
        return CheckResult(CHECK_NAME, "fail", "; ".join(problems), measurements)
    return CheckResult(CHECK_NAME, "pass", "within tolerance", measurements)


def estimate_mm_per_px(
    image: np.ndarray,
    known_length_mm: float,
    blur_kernel: int = 5,
    morph_kernel: int = 3,
    min_contrast: float = 60.0,
    min_object_px: float = 20.0,
) -> float:
    """Calibration factor from a reference block of known length.

    The largest bright object is found with the same blur, Otsu and morphology steps as the part,
    and its long side (in px) is divided into the known length. The defaults match the product
    specs; `min_contrast` rejects an image that shows no block and `min_object_px` one whose block is
    too small to measure (the contour is only good to about a pixel, so a 20 px block is 5% uncertain).
    """
    if known_length_mm <= 0:
        raise ValueError("known_length_mm must be positive")
    blurred = gaussian_blur(to_gray(image), blur_kernel)
    _, binary = otsu_threshold(blurred)
    if class_contrast(blurred, binary) < min_contrast:
        raise ValueError("no bright object found in the calibration image")
    binary = morph_close(morph_open(binary, morph_kernel), morph_kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("no bright object found in the calibration image")
    block = min_area_rect(max(contours, key=cv2.contourArea))
    if block.length_px < min_object_px:
        raise ValueError(
            f"the calibration object is {block.length_px:.0f} px long; "
            f"at least {min_object_px:.0f} px are needed"
        )
    return known_length_mm / block.length_px
