"""Missing-feature detection by template matching (SPEC 4.4)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from qcinspect.vision.part import PartSegmentation
from qcinspect.vision.preprocess import gaussian_blur
from qcinspect.vision.results import CheckResult

CHECK_NAME = "features"


def correlation_map(search: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation (`TM_CCOEFF_NORMED`) of the template at every position.

    The score removes each window's mean and scale, so it is mostly insensitive to brightness and
    contrast changes such as the lighting gradient. Entry (y, x) belongs to the window whose
    top-left corner is (x, y).
    """
    return cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)


def pick_peaks(scores: np.ndarray, min_score: float, window: tuple[int, int]) -> list[tuple[float, int, int]]:
    """Peaks at or above `min_score`, best first, with non-maximum suppression.

    After a peak is accepted, a window of `window` = (width, height) centred on it is cleared, so one
    feature is counted once even though its correlation is high on neighbouring pixels.
    """
    scores = scores.copy()
    half_w, half_h = window[0] // 2, window[1] // 2
    peaks = []
    while True:
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < min_score:
            return peaks
        peaks.append((float(best), x, y))
        scores[max(0, y - half_h) : y + half_h + 1, max(0, x - half_w) : x + half_w + 1] = -1.0


def _search_region(part: PartSegmentation, template_size: tuple[int, int], image_shape: tuple[int, ...]):
    """The part's bounding rectangle plus a template-sized margin, clipped to the image."""
    x, y, w, h = cv2.boundingRect(part.contour)
    margin_x, margin_y = template_size
    height, width = image_shape[:2]
    x0, y0 = max(0, x - margin_x), max(0, y - margin_y)
    x1, y1 = min(width, x + w + margin_x), min(height, y + h + margin_y)
    return x0, y0, x1, y1


def find_feature(part: PartSegmentation, feature: Any, spec: Any) -> list[tuple[float, float, float]]:
    """Matches of one feature inside the part's bounding box, as (score, centre_x, centre_y)."""
    template = gaussian_blur(feature.template_image, spec.preprocess.blur_kernel)
    t_h, t_w = template.shape
    x0, y0, x1, y1 = _search_region(part, (t_w, t_h), part.blurred.shape)
    search = part.blurred[y0:y1, x0:x1]
    if search.shape[0] < t_h or search.shape[1] < t_w:
        return []
    peaks = pick_peaks(correlation_map(search, template), feature.min_score, (t_w, t_h))
    return [(score, x0 + x + (t_w - 1) / 2, y0 + y + (t_h - 1) / 2) for score, x, y in peaks]


def features(part: PartSegmentation, spec: Any) -> CheckResult:
    """The `features` check: each spec feature must be found at least `expected_count` times."""
    details = []
    summary = []
    failed = False
    for feature in spec.features:
        matches = find_feature(part, feature, spec)
        found = len(matches)
        failed = failed or found < feature.expected_count
        summary.append(f"{found}/{feature.expected_count} {feature.name} found")
        details.append(
            {
                "name": feature.name,
                "expected": feature.expected_count,
                "found": found,
                "scores": [round(score, 3) for score, _, _ in matches],
                "positions_px": [[round(x, 1), round(y, 1)] for _, x, y in matches],
            }
        )
    measurements = {
        "expected": sum(d["expected"] for d in details),
        "found": sum(d["found"] for d in details),
        "features": details,
    }
    return CheckResult(CHECK_NAME, "fail" if failed else "pass", ", ".join(summary), measurements)
