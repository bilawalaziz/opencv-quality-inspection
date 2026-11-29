"""T4: part_detected finds the part on good images and fails on an empty belt."""

import cv2
import pytest

from qcinspect import synthetic
from qcinspect.vision.part import part_detected
from qcinspect.vision.preprocess import to_gray

PRODUCTS = ["bracket-a", "plate-b"]
SEEDS = range(5)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_good_part_is_detected(specs, product, seed):
    spec = specs[product]
    check, part = part_detected(synthetic.make_part_image(product, (), seed), spec)
    assert check.status == "pass"
    assert part is not None
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    # The outline area is the plate without its holes: they are inner openings.
    assert check.measurements["area_mm2"] == pytest.approx(geometry.length_mm * geometry.width_mm, rel=0.02)
    assert cv2.countNonZero(part.filled_mask) > cv2.countNonZero(part.binary)  # holes are in the mask only


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_empty_belt_fails(specs, product, seed):
    check, part = part_detected(synthetic.make_part_image(product, ("empty",), seed), specs[product])
    assert check.status == "fail"
    assert check.reason == "no part detected"
    assert part is None


def test_a_small_bright_object_is_not_a_part(specs):
    image = synthetic.make_part_image("bracket-a", ("empty",), 0)
    cv2.rectangle(image, (300, 200), (330, 220), 170, -1)  # 6 x 4 mm, below min_part_area_mm2
    assert part_detected(image, specs["bracket-a"])[0].status == "fail"


def test_colour_input_gives_the_same_answer(specs):
    grey = synthetic.make_part_image("plate-b", (), 1)
    bgr = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    expected = part_detected(grey, specs["plate-b"])[0]
    assert part_detected(to_gray(bgr), specs["plate-b"])[0].measurements == expected.measurements
