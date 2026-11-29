"""T6: spots and scratches are found and typed; good parts, even with a lighting gradient, are clean."""

import pytest

from qcinspect import synthetic
from qcinspect.vision.part import part_detected
from qcinspect.vision.surface import surface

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
