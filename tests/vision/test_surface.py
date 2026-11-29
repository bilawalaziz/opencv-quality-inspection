"""T6: spots and scratches are found and typed; good parts, even with a lighting gradient, are clean."""

import math

import cv2
import numpy as np
import pytest

from qcinspect import synthetic
from qcinspect.vision.part import part_detected
from qcinspect.vision.surface import designed_openings, find_defects, surface

PRODUCTS = ["bracket-a", "plate-b"]
SEEDS = range(5)


def run_surface(specs, product, defects, seed):
    spec = specs[product]
    image = synthetic.make_part_image(product, defects, seed)
    _, part = part_detected(image, spec)
    return surface(part, spec)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_good_part_has_no_defects(specs, product, seed):
    result = run_surface(specs, product, (), seed)
    assert result.status == "pass"
    assert result.measurements == {"count": 0, "defects": []}


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_spot_is_the_only_defect_found_and_typed_spot(specs, product, seed):
    truth = synthetic.render_part(product, ("spot",), seed).truth
    result = run_surface(specs, product, ("spot",), seed)
    assert result.status == "fail"
    assert result.measurements["count"] == 1
    defect = result.measurements["defects"][0]
    assert defect["type"] == "spot"
    x, y, w, h = defect["bbox_px"]
    assert x <= truth.spot[0] <= x + w
    assert y <= truth.spot[1] <= y + h


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_scratch_is_typed_scratch_with_about_the_drawn_length(specs, product, seed):
    truth = synthetic.render_part(product, ("scratch",), seed).truth
    result = run_surface(specs, product, ("scratch",), seed)
    assert result.status == "fail"
    assert result.measurements["count"] == 1
    defect = result.measurements["defects"][0]
    assert defect["type"] == "scratch"
    assert defect["length_mm"] == pytest.approx(truth.scratch_length_mm, rel=0.2)
    assert "scratch" in result.reason


@pytest.mark.parametrize("product", PRODUCTS)
def test_spot_and_scratch_together_are_both_reported(specs, product):
    result = run_surface(specs, product, ("spot", "scratch"), 3)
    assert sorted(d["type"] for d in result.measurements["defects"]) == ["scratch", "spot"]
    assert result.measurements["count"] == 2


@pytest.mark.parametrize("product", PRODUCTS)
def test_holes_are_not_defects_but_a_missing_hole_is_not_a_surface_defect_either(specs, product):
    assert run_surface(specs, product, ("missing_hole",), 2).status == "pass"


@pytest.mark.parametrize("product", PRODUCTS)
def test_size_defects_do_not_fail_surface(specs, product):
    assert run_surface(specs, product, ("oversize",), 1).status == "pass"
    assert run_surface(specs, product, ("undersize",), 1).status == "pass"


def paint_dark(image, shape, grey, rng_seed=1):
    """Paint a dark shape on a finished image, with the camera's sensor noise on its pixels.

    `shape` is ("disk", (x, y), area_mm2) or ("line", (x, y), (length_px, width_px)).
    """
    kind, (x, y), size = shape
    mask = np.zeros(image.shape, np.uint8)
    if kind == "disk":
        radius = round(math.sqrt(size / synthetic.MM_PER_PX**2 / math.pi))
        cv2.circle(mask, (round(x), round(y)), radius, 1, -1)
    else:
        length_px, width_px = size
        cv2.line(
            mask, (round(x - length_px / 2), round(y)), (round(x + length_px / 2), round(y)), 1, width_px
        )
    noise = np.random.default_rng(rng_seed).normal(0.0, synthetic.NOISE_SIGMA, int(mask.sum()))
    out = image.astype(np.float32)
    out[mask > 0] = grey + noise
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def surface_with_paint(specs, product, shape_offset, shape, grey, seed=0, spec=None):
    """Surface result for a good part with a dark shape painted `shape_offset` px below the centre."""
    spec = spec or specs[product]
    rendered = synthetic.render_part(product, (), seed)
    cx, cy = rendered.truth.centre_px
    kind, _, size = shape
    image = paint_dark(rendered.image, (kind, (cx, cy + shape_offset), size), grey)
    _, part = part_detected(image, spec)
    return surface(part, spec)


@pytest.mark.parametrize("product", PRODUCTS)
def test_real_holes_are_recognised_as_designed_holes(specs, product):
    spec = specs[product]
    for seed in SEEDS:
        _, part = part_detected(synthetic.make_part_image(product, (), seed), spec)
        count, *_ = cv2.connectedComponentsWithStats(designed_openings(part, spec), connectivity=8)
        assert count - 1 == len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize(("area_mm2", "grey"), [(80, 60), (80, 90), (100, 60), (100, 90)])
def test_large_dark_disk_is_a_defect_not_a_hole(specs, product, area_mm2, grey):
    # Larger than the product's hole area window: only the area limit rejects it, since a disk is as
    # round as a hole.
    result = surface_with_paint(specs, product, 8, ("disk", None, area_mm2), grey)
    assert result.status == "fail"
    assert result.measurements["count"] >= 1


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("width_px", [3, 4])
@pytest.mark.parametrize("grey", [30, 50])
def test_thick_dark_scratch_is_a_defect_not_a_hole(specs, product, width_px, grey):
    # 20 mm long; its Otsu-dark band is about 20 mm2 after blurring. The hole area window is widened
    # to include it, so only its shape can keep it from being masked as a hole.
    probe = specs[product].model_copy(deep=True)
    probe.surface.opening_min_area_mm2 = 10.0
    result = surface_with_paint(specs, product, 8, ("line", None, (100, width_px)), grey, spec=probe)
    assert result.status == "fail"
    assert result.measurements["count"] >= 1


@pytest.mark.parametrize("product", PRODUCTS)
def test_thick_dark_scratch_is_outside_the_designed_openings(specs, product):
    spec = specs[product]
    rendered = synthetic.render_part(product, (), 0)
    cx, cy = rendered.truth.centre_px
    image = paint_dark(rendered.image, ("line", (cx, cy + 8), (100, 4)), 40)
    _, part = part_detected(image, spec)
    holes = designed_openings(part, spec)
    assert holes[round(cy) + 8, round(cx)] == 0
    count, *_ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    assert count - 1 == len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)


def spot_on_row(specs, product, from_edge_px, grey=70):
    """A small dark disk on the plate's middle row, `from_edge_px` inside its left edge."""
    spec = specs[product]
    rendered = synthetic.render_part(product, (), 0)
    _, part = part_detected(rendered.image, spec)
    row = round(rendered.truth.centre_px[1])
    left = int(np.nonzero(part.filled_mask[row])[0].min())
    x = left + from_edge_px
    image = paint_dark(rendered.image, ("disk", (x, row), 2.0), grey)
    _, part = part_detected(image, spec)
    return spec, part, (x, row)


@pytest.mark.parametrize("product", PRODUCTS)
def test_defect_size_filter_follows_min_defect_area(specs, product):
    spec, part, _ = spot_on_row(specs, product, 40)
    probe = spec.model_copy(deep=True)
    probe.surface.min_defect_area_mm2 = 0.01
    found = find_defects(part, probe)
    assert len(found) == 1
    area = found[0]["area_mm2"]
    probe.surface.min_defect_area_mm2 = area - 0.02
    assert len(find_defects(part, probe)) == 1
    probe.surface.min_defect_area_mm2 = area + 0.02
    assert find_defects(part, probe) == []


@pytest.mark.parametrize("product", PRODUCTS)
def test_marks_inside_the_edge_margin_are_not_inspected(specs, product):
    margin_px = round(specs[product].surface.edge_margin_mm / synthetic.MM_PER_PX)
    # Grey 110 is above the Otsu level, so the mark stays inside the part outline instead of joining the belt.
    spec, near, (x, y) = spot_on_row(specs, product, margin_px // 2, grey=110)
    assert cv2.distanceTransform(near.filled_mask, cv2.DIST_L2, 3)[y, x] < margin_px  # precondition
    assert find_defects(near, spec) == []
    # The same mark well inside the plate is reported.
    spec, inside, _ = spot_on_row(specs, product, 3 * margin_px, grey=110)
    assert len(find_defects(inside, spec)) == 1
