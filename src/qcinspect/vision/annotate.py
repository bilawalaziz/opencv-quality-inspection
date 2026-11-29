"""Annotated result image (SPEC 4.5): the findings drawn on a copy of the input."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from qcinspect.vision.dimensions import min_area_rect
from qcinspect.vision.part import PartSegmentation
from qcinspect.vision.results import CheckResult, InspectionResult

GREEN = (0, 200, 0)
RED = (0, 0, 230)
WHITE = (255, 255, 255)
BANNER_HEIGHT = 36
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _check(result: InspectionResult, name: str) -> CheckResult:
    return next(check for check in result.checks if check.name == name)


def _draw_part_box(canvas: np.ndarray, part: PartSegmentation, result: InspectionResult) -> None:
    dimensions = _check(result, "dimensions")
    colour = GREEN if dimensions.status == "pass" else RED
    box = np.round(min_area_rect(part.contour).box_points).astype(np.int32)
    cv2.polylines(canvas, [box], isClosed=True, color=colour, thickness=2, lineType=cv2.LINE_AA)
    measured = dimensions.measurements
    label = f"{measured['length_mm']:.1f} x {measured['width_mm']:.1f} mm"
    corner = box[np.argmin(box.sum(axis=1))]  # top-left corner of the box
    origin = (int(corner[0]), max(int(corner[1]) - 8, BANNER_HEIGHT + 14))
    cv2.putText(canvas, label, origin, FONT, 0.55, colour, 2, cv2.LINE_AA)


def _draw_defects(canvas: np.ndarray, result: InspectionResult) -> None:
    for defect in _check(result, "surface").measurements.get("defects", []):
        x, y, w, h = defect["bbox_px"]
        cv2.rectangle(canvas, (x - 4, y - 4), (x + w + 4, y + h + 4), RED, 2, cv2.LINE_AA)
        cv2.putText(canvas, defect["type"], (x - 4, y - 10), FONT, 0.5, RED, 1, cv2.LINE_AA)


def _draw_features(canvas: np.ndarray, spec: Any, result: InspectionResult) -> None:
    details = _check(result, "features").measurements.get("features", [])
    for feature, detail in zip(spec.features, details, strict=True):
        radius = max(feature.template_image.shape) // 3
        for x, y in detail["positions_px"]:
            cv2.circle(canvas, (round(x), round(y)), radius, GREEN, 2, cv2.LINE_AA)


def _draw_banner(canvas: np.ndarray, result: InspectionResult) -> None:
    colour = GREEN if result.result == "PASS" else RED
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], BANNER_HEIGHT), colour, cv2.FILLED)
    text = result.result
    if result.failed_checks:
        text += "  " + ", ".join(result.failed_checks)
    cv2.putText(canvas, f"{result.product_id}: {text}", (10, 25), FONT, 0.75, WHITE, 2, cv2.LINE_AA)


def annotate_image(
    image: np.ndarray, spec: Any, result: InspectionResult, part: PartSegmentation | None
) -> bytes:
    """PNG bytes of the input with the part box, defect boxes, matched features and a banner drawn on.

    The part box is green when the dimensions are within tolerance and red otherwise. Without a
    detected part only the banner is drawn.
    """
    canvas = _to_bgr(image)
    if part is not None:
        _draw_part_box(canvas, part, result)
        _draw_defects(canvas, result)
        _draw_features(canvas, spec, result)
    _draw_banner(canvas, result)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("could not encode the annotated image as PNG")
    return encoded.tobytes()
