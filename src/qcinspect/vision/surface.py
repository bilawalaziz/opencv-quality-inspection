"""Surface defects: spots and scratches (SPEC 4.3)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from qcinspect.vision.part import PartSegmentation
from qcinspect.vision.preprocess import adaptive_threshold, dilate, erode, morph_close, morph_open
from qcinspect.vision.results import CheckResult

CHECK_NAME = "surface"


def _mm_to_px(mm: float, spec: Any) -> int:
    return round(mm / spec.calibration.mm_per_px)


def _circularity(component: np.ndarray) -> float:
    """4*pi*area / perimeter**2 of a component's outer contour: 1 for a disk, near 0 for a thin line."""
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    return 4.0 * np.pi * cv2.contourArea(contour) / perimeter**2 if perimeter > 0 else 0.0


def designed_openings(part: PartSegmentation, spec: Any) -> np.ndarray:
    """Mask of the part's holes: inner openings that are hole-like.

    An opening is plate area where the Otsu image is dark. It counts as a designed hole when its
    area lies between `ignore_openings_larger_than_mm2` and `opening_max_area_mm2` and its
    circularity is at least `opening_min_circularity`. Anything else stays out of this mask so it
    is still inspected: a small dark spot that fell below the Otsu level, a large dark stain, or a
    thick dark scratch (the blur widens its Otsu-dark band until its area passes the lower limit).
    """
    openings = cv2.bitwise_and(part.filled_mask, cv2.bitwise_not(part.binary))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(openings, connectivity=8)
    mm2_per_px2 = spec.calibration.mm_per_px**2
    surface = spec.surface
    holes = np.zeros_like(openings)
    for label in range(1, count):
        area_mm2 = stats[label, cv2.CC_STAT_AREA] * mm2_per_px2
        if not surface.ignore_openings_larger_than_mm2 <= area_mm2 <= surface.opening_max_area_mm2:
            continue
        component = (labels == label).astype(np.uint8)
        if _circularity(component) >= surface.opening_min_circularity:
            holes[component > 0] = 255
    return holes


def inspection_mask(part: PartSegmentation, spec: Any) -> np.ndarray:
    """Where defects are looked for: the part eroded by the edge margin, minus its holes.

    Edges are not inspected because the plate edge and the hole rims are real brightness steps, not
    defects. The holes are grown a little because their rims blur over a pixel or two.
    """
    inside = erode(part.filled_mask, _mm_to_px(spec.surface.edge_margin_mm, spec))
    holes = dilate(designed_openings(part, spec), _mm_to_px(spec.surface.hole_margin_mm, spec))
    return cv2.bitwise_and(inside, cv2.bitwise_not(holes))


def _classify(points_xy: np.ndarray, spec: Any) -> tuple[str, float]:
    """Scratch or spot, and the blob's length in mm.

    Sides come from `minAreaRect` over pixel centres, so each is one pixel short of the blob's
    extent; adding 1 px also keeps a one-pixel-wide line from dividing by zero.
    """
    _, (w, h), _ = cv2.minAreaRect(points_xy)
    long_side, short_side = max(w, h) + 1.0, min(w, h) + 1.0
    kind = "scratch" if long_side / short_side >= spec.surface.scratch_min_aspect_ratio else "spot"
    return kind, long_side * spec.calibration.mm_per_px


def find_defects(part: PartSegmentation, spec: Any) -> list[dict[str, Any]]:
    """Adaptive threshold, opening, closing, then size filter and classification of each blob."""
    surface = spec.surface
    dark = adaptive_threshold(part.blurred, surface.adaptive_block_size, surface.adaptive_c)
    dark = cv2.bitwise_and(dark, inspection_mask(part, spec))
    dark = morph_open(dark, spec.preprocess.morph_kernel)  # drop isolated noise pixels
    dark = morph_close(dark, spec.preprocess.morph_kernel)  # rejoin scratch segments

    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    mm2_per_px2 = spec.calibration.mm_per_px**2
    defects = []
    for label in range(1, count):
        area_px = int(stats[label, cv2.CC_STAT_AREA])
        if area_px * mm2_per_px2 < surface.min_defect_area_mm2:
            continue
        ys, xs = np.nonzero(labels == label)
        kind, length_mm = _classify(np.column_stack([xs, ys]).astype(np.float32), spec)
        defects.append(
            {
                "type": kind,
                "area_mm2": round(area_px * mm2_per_px2, 2),
                "length_mm": round(length_mm, 2),
                "bbox_px": [
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    int(stats[label, cv2.CC_STAT_WIDTH]),
                    int(stats[label, cv2.CC_STAT_HEIGHT]),
                ],
            }
        )
    return defects


def surface(part: PartSegmentation, spec: Any) -> CheckResult:
    """The `surface` check: fails when any spot or scratch is found on the plate."""
    defects = find_defects(part, spec)
    measurements = {"count": len(defects), "defects": defects}
    if not defects:
        return CheckResult(CHECK_NAME, "pass", "no defects", measurements)
    described = ", ".join(
        f"{d['type']} {d['length_mm']:.1f} mm" if d["type"] == "scratch" else f"spot {d['area_mm2']:.1f} mm2"
        for d in defects
    )
    plural = "defect" if len(defects) == 1 else "defects"
    return CheckResult(CHECK_NAME, "fail", f"{len(defects)} {plural}: {described}", measurements)
