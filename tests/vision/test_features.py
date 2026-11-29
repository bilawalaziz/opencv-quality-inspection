"""T7: template matching counts the holes; a missing hole is one fewer; a spot is not a hole."""

import math

import numpy as np
import pytest

from qcinspect import synthetic
from qcinspect.vision.features import features, pick_peaks
from qcinspect.vision.part import part_detected

PRODUCTS = ["bracket-a", "plate-b"]
SEEDS = range(5)


def run_features(specs, product, defects, seed):
    spec = specs[product]
    image = synthetic.make_part_image(product, defects, seed)
    _, part = part_detected(image, spec)
    return features(part, spec)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_good_part_finds_every_hole_at_its_position(specs, product, seed):
    expected = len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)
    result = run_features(specs, product, (), seed)
    assert result.status == "pass"
    assert result.measurements["expected"] == expected
    assert result.measurements["found"] == expected
    truth = synthetic.render_part(product, (), seed).truth
    found = result.measurements["features"][0]["positions_px"]
    for hole in truth.hole_centres_px:
        assert min(math.dist(hole, p) for p in found) < 1.5
    assert all(score > 0.95 for score in result.measurements["features"][0]["scores"])


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_missing_hole_finds_one_fewer_and_fails(specs, product, seed):
    expected = len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)
    result = run_features(specs, product, ("missing_hole",), seed)
    assert result.status == "fail"
    assert result.measurements["found"] == expected - 1
    assert result.reason == f"{expected - 1}/{expected} {specs[product].features[0].name} found"


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("defect", ["spot", "scratch", "oversize", "undersize"])
def test_other_defects_do_not_change_the_hole_count(specs, product, defect):
    expected = len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)
    for seed in SEEDS:
        result = run_features(specs, product, (defect,), seed)
        assert result.status == "pass"
        assert result.measurements["found"] == expected


@pytest.mark.parametrize("product", PRODUCTS)
def test_an_extra_hole_still_passes_with_more_found_than_expected(specs, product):
    spec = specs[product]
    expected = len(synthetic.PRODUCT_GEOMETRY[product].hole_centres_mm)
    rendered = synthetic.render_part(product, (), 1)
    image = rendered.image.copy()
    template = synthetic.make_template(product)
    cx, cy = (round(v) for v in rendered.truth.centre_px)  # the middle of the plate is free of holes
    h, w = template.shape
    image[cy - h // 2 : cy - h // 2 + h, cx - w // 2 : cx - w // 2 + w] = template
    _, part = part_detected(image, spec)
    result = features(part, spec)
    assert result.measurements["found"] == expected + 1
    assert result.status == "pass"


def test_peak_picking_counts_a_broad_peak_once_and_stops_at_min_score():
    scores = np.zeros((60, 60), np.float32)
    scores[20:23, 20:23] = [[0.85, 0.9, 0.85], [0.9, 1.0, 0.9], [0.85, 0.9, 0.85]]  # one feature
    scores[45, 45] = 0.95  # another, far away
    scores[10, 50] = 0.5  # below min_score
    peaks = pick_peaks(scores, min_score=0.8, window=(11, 11))
    assert [(x, y) for _, x, y in peaks] == [(21, 21), (45, 45)]
