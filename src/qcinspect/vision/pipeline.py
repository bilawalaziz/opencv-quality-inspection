"""The inspection pipeline: runs the checks in order and assembles the result."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from qcinspect.vision.annotate import annotate_image
from qcinspect.vision.dimensions import dimensions
from qcinspect.vision.features import features
from qcinspect.vision.part import part_detected
from qcinspect.vision.preprocess import to_gray
from qcinspect.vision.results import CheckResult, InspectionResult
from qcinspect.vision.surface import surface

CHECK_ORDER = ("part_detected", "dimensions", "surface", "features")


def inspect(image: np.ndarray, spec: Any, annotate: bool = False) -> tuple[InspectionResult, bytes | None]:
    """Inspect one image against a product spec.

    Runs `part_detected`, `dimensions`, `surface` and `features`; when no part is found the other
    three are reported as skipped. The result is PASS only if every check passes. `duration_ms`
    covers the checks, not the optional annotated PNG, which is returned as bytes (or None).
    """
    started = perf_counter()
    gray = to_gray(image)
    part_check, part = part_detected(gray, spec)
    checks = [part_check]
    if part is None:
        checks += [CheckResult(name, "skipped", "no part detected") for name in CHECK_ORDER[1:]]
    else:
        checks += [dimensions(part, spec), surface(part, spec), features(part, spec)]
    duration_ms = (perf_counter() - started) * 1000.0

    passed = all(check.status == "pass" for check in checks)
    result = InspectionResult(
        spec.product_id, spec.version, "PASS" if passed else "FAIL", checks, duration_ms
    )
    png = annotate_image(image, spec, result, part) if annotate else None
    return result, png
