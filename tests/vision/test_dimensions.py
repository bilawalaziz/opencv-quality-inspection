"""T5: dimensions against tolerance, and the calibration helper."""

import cv2
import numpy as np
import pytest

from qcinspect import synthetic
from qcinspect.vision.dimensions import dimensions, estimate_mm_per_px, min_area_rect
from qcinspect.vision.part import part_detected

PRODUCTS = ["bracket-a", "plate-b"]
SEEDS = range(5)


def measure(specs, product, defects, seed):
    spec = specs[product]
    _, part = part_detected(synthetic.make_part_image(product, defects, seed), spec)
    return dimensions(part, spec)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_good_part_is_within_03_mm_of_nominal(specs, product, seed):
    result = measure(specs, product, (), seed)
    assert result.status == "pass"
    assert abs(result.measurements["length_dev_mm"]) <= 0.3
    assert abs(result.measurements["width_dev_mm"]) <= 0.3


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_oversize_fails_on_length(specs, product, seed):
    result = measure(specs, product, ("oversize",), seed)
    assert result.status == "fail"
    assert result.reason.startswith("length")
    assert "width" not in result.reason
    assert result.measurements["length_dev_mm"] == pytest.approx(3.0, abs=0.3)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_undersize_fails_on_width(specs, product, seed):
    result = measure(specs, product, ("undersize",), seed)
    assert result.status == "fail"
    assert result.reason.startswith("width")
    assert "length" not in result.reason
    assert result.measurements["width_dev_mm"] == pytest.approx(-3.0, abs=0.3)


def test_angle_is_the_tilt_of_the_part(specs):
    truth = synthetic.render_part("bracket-a", (), seed=4).truth
    result = measure(specs, "bracket-a", (), 4)
    assert result.measurements["angle_deg"] == pytest.approx(truth.angle_deg, abs=0.3)


def test_tolerance_decides_between_pass_and_fail(specs):
    spec = specs["bracket-a"]
    _, part = part_detected(synthetic.make_part_image("bracket-a", (), 0), spec)
    deviation = abs(dimensions(part, spec).measurements["length_dev_mm"])
    assert deviation > 0.02  # the margins below only make sense for a measurable deviation
    narrow = spec.model_copy(deep=True)
    narrow.dimensions.length_mm.tolerance = deviation - 0.02
    assert dimensions(part, narrow).status == "fail"
    narrow.dimensions.length_mm.tolerance = deviation + 0.02
    assert dimensions(part, narrow).status == "pass"


@pytest.mark.parametrize("length_mm", [40.0, 60.0, 100.0])
@pytest.mark.parametrize("seed", SEEDS)
def test_calibration_recovers_mm_per_px_within_1_percent(length_mm, seed):
    image = synthetic.make_reference_block(length_mm, mm_per_px=0.2, seed=seed)
    assert estimate_mm_per_px(image, length_mm) == pytest.approx(0.2, rel=0.01)


def test_calibration_rejects_an_image_without_an_object():
    empty = synthetic.make_part_image("bracket-a", ("empty",), 0)
    with pytest.raises(ValueError, match="no bright object"):
        estimate_mm_per_px(empty, 50.0)


def test_calibration_rejects_an_object_too_small_to_measure():
    image = np.full((480, 640), synthetic.BELT_GREY, np.uint8)
    image[200:203, 300:303] = 230  # a 3 x 3 px speck: its length is only good to a pixel
    with pytest.raises(ValueError, match="at least 20 px"):
        estimate_mm_per_px(image, 50.0)
    image[200:240, 300:380] = 230  # 80 x 40 px is measurable
    assert estimate_mm_per_px(image, 50.0) == pytest.approx(50.0 / 79.0)


@pytest.mark.parametrize(("w", "h"), [(200, 50), (50, 200)])
def test_axis_aligned_rect_reads_one_pixel_short(w, h):
    # The contour runs through boundary pixel centres, so a 200 x 50 px block measures 199 x 49.
    block = np.zeros((480, 640), np.uint8)
    block[100 : 100 + h, 100 : 100 + w] = 255
    contours, _ = cv2.findContours(block, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect = min_area_rect(contours[0])
    assert (rect.length_px, rect.width_px) == (199.0, 49.0)
    assert rect.angle_deg == 0.0
