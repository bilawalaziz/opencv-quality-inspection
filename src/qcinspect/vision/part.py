"""Part segmentation and the `part_detected` check (SPEC 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from qcinspect.vision.preprocess import gaussian_blur, morph_close, morph_open, otsu_threshold
from qcinspect.vision.results import CheckResult

CHECK_NAME = "part_detected"


@dataclass(frozen=True)
class PartSegmentation:
    """What later checks need from the segmentation."""

    contour: np.ndarray  # outer contour of the part, points in px
    area_px: float
    filled_mask: np.ndarray  # contour filled solid, holes included (255 inside)
    binary: np.ndarray  # cleaned Otsu image: part is 255, belt and holes are 0
    blurred: np.ndarray  # blurred grayscale the segmentation ran on
    threshold: float  # Otsu level


def segment_part(gray: np.ndarray, spec: Any) -> PartSegmentation | None:
    """Find the part: blur, Otsu, opening, closing, largest external contour.

    Returns None when the image holds no part: too little contrast between bright and dark
    pixels, or no contour of at least `part.min_part_area_mm2`. `spec` is a validated product spec.
    """
    blurred = gaussian_blur(gray, spec.preprocess.blur_kernel)
    level, binary = otsu_threshold(blurred)

    bright = blurred[binary > 0]
    dark = blurred[binary == 0]
    if bright.size == 0 or dark.size == 0:
        return None
    if float(bright.mean()) - float(dark.mean()) < spec.part.min_contrast:
        return None

    binary = morph_open(binary, spec.preprocess.morph_kernel)
    binary = morph_close(binary, spec.preprocess.morph_kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(contour))
    if area_px * spec.calibration.mm_per_px**2 < spec.part.min_part_area_mm2:
        return None

    filled = np.zeros_like(binary)
    cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
    return PartSegmentation(contour, area_px, filled, binary, blurred, level)


def part_detected(gray: np.ndarray, spec: Any) -> tuple[CheckResult, PartSegmentation | None]:
    """The `part_detected` check. Fails with "no part detected" when nothing part-sized is found."""
    part = segment_part(gray, spec)
    if part is None:
        return CheckResult(CHECK_NAME, "fail", "no part detected", {}), None
    measurements = {
        "area_mm2": round(part.area_px * spec.calibration.mm_per_px**2, 2),
        "threshold": round(part.threshold, 1),
    }
    return CheckResult(CHECK_NAME, "pass", "part found", measurements), part
