"""T8 / SPEC 4.5: the annotated image shows the findings in the right colours at the right places."""

import cv2
import numpy as np
import pytest

from qcinspect import synthetic
from qcinspect.vision.annotate import GREEN, RED
from qcinspect.vision.dimensions import min_area_rect
from qcinspect.vision.part import part_detected
from qcinspect.vision.pipeline import inspect

PRODUCTS = ["bracket-a", "plate-b"]
TOLERANCE = 40  # per channel; anti-aliased lines blend a little with the background


def annotate(specs, product, defects, seed=1):
    image = synthetic.make_part_image(product, defects, seed)
    result, png = inspect(image, specs[product], annotate=True)
    return result, image, cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def has_colour(canvas, point, colour, radius=2):
    """Whether any pixel within `radius` of `point` is (nearly) `colour`."""
    x, y = round(point[0]), round(point[1])
    window = canvas[max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1].astype(int)
    return bool((np.abs(window - np.array(colour)).max(axis=2) <= TOLERANCE).any())


def box_edge_midpoints(specs, product, image):
    _, part = part_detected(image, specs[product])
    corners = min_area_rect(part.contour).box_points
    return [(corners[i] + corners[(i + 1) % 4]) / 2 for i in range(4)]


@pytest.mark.parametrize("product", PRODUCTS)
def test_banner_is_green_on_pass_and_red_on_fail(specs, product):
    assert annotate(specs, product, ())[0].result == "PASS"
    assert has_colour(annotate(specs, product, ())[2], (5, 5), GREEN, radius=0)
    _, _, failed = annotate(specs, product, ("spot",))
    assert has_colour(failed, (5, 5), RED, radius=0)
    _, _, empty = annotate(specs, product, ("empty",))
    assert has_colour(empty, (5, 5), RED, radius=0)


@pytest.mark.parametrize("product", PRODUCTS)
def test_part_box_is_green_within_tolerance_and_red_when_oversize(specs, product):
    _, image, good = annotate(specs, product, ())
    for point in box_edge_midpoints(specs, product, image):
        assert has_colour(good, point, GREEN)
        assert not has_colour(good, point, RED)
    _, image, oversize = annotate(specs, product, ("oversize",))
    for point in box_edge_midpoints(specs, product, image):
        assert has_colour(oversize, point, RED)
        assert not has_colour(oversize, point, GREEN)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("defect", ["spot", "scratch"])
def test_defects_are_boxed_in_red_along_their_bbox(specs, product, defect):
    result, _, annotated = annotate(specs, product, (defect,))
    boxes = [d["bbox_px"] for d in result.checks[2].measurements["defects"]]
    assert boxes
    for x, y, w, h in boxes:  # the box is drawn 4 px outside the blob
        for point in [(x - 4, y + h / 2), (x + w + 4, y + h / 2), (x + w / 2, y - 4), (x + w / 2, y + h + 4)]:
            assert has_colour(annotated, point, RED)


@pytest.mark.parametrize("product", PRODUCTS)
def test_matched_holes_are_circled_in_green_and_a_missing_hole_is_not(specs, product):
    spec = specs[product]
    result, _, annotated = annotate(specs, product, ("missing_hole",))
    radius = max(spec.features[0].template_image.shape) // 3
    positions = result.checks[3].measurements["features"][0]["positions_px"]
    assert len(positions) == len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm) - 1
    for x, y in positions:
        assert has_colour(annotated, (x + radius, y), GREEN)
        assert has_colour(annotated, (x - radius, y), GREEN)
    missing = synthetic.render_part(product, ("missing_hole",), 1).truth.missing_hole_px
    for dx, dy in [(radius, 0), (-radius, 0), (0, radius), (0, -radius)]:
        assert not has_colour(annotated, (missing[0] + dx, missing[1] + dy), GREEN)
