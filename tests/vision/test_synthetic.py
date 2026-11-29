"""T2: the synthetic generator is reproducible and draws each defect where it says it does."""

import math

import numpy as np
import pytest

from qcinspect import synthetic

PRODUCTS = sorted(synthetic.PRODUCT_GEOMETRY)
BRIGHT = 100  # halfway between belt and plate grey: counts plate pixels
MAX_SAMPLE_BYTES = 300 * 1024


def changed_pixels(product, defect, seed, threshold=15):
    good = synthetic.make_part_image(product, (), seed).astype(int)
    bad = synthetic.make_part_image(product, (defect,), seed).astype(int)
    return np.argwhere(np.abs(good - bad) > threshold)  # rows of (y, x)


def test_same_seed_gives_identical_image():
    a = synthetic.make_part_image("bracket-a", ("spot",), seed=7)
    b = synthetic.make_part_image("bracket-a", ("spot",), seed=7)
    assert np.array_equal(a, b)


def test_different_seed_gives_different_image():
    a = synthetic.make_part_image("bracket-a", (), seed=1)
    b = synthetic.make_part_image("bracket-a", (), seed=2)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("product", PRODUCTS)
def test_image_is_640x480_grey_uint8(product):
    image = synthetic.make_part_image(product, (), seed=0)
    assert image.shape == (480, 640)
    assert image.dtype == np.uint8


@pytest.mark.parametrize("product", PRODUCTS)
def test_good_part_has_plate_and_holes(product):
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    truth = synthetic.render_part(product, (), seed=3).truth
    assert len(truth.hole_centres_px) == len(geometry.hole_centres_mm)
    image = synthetic.make_part_image(product, (), seed=3)
    plate_area_px = geometry.length_mm * geometry.width_mm * synthetic.PX_PER_MM**2
    holes_px = len(geometry.hole_centres_mm) * math.pi * (geometry.hole_diameter_mm * 2.5) ** 2
    bright = np.count_nonzero(image > BRIGHT)
    assert bright == pytest.approx(plate_area_px - holes_px, rel=0.005)


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spot_changes_only_the_spot_disk(product, seed):
    truth = synthetic.render_part(product, ("spot",), seed).truth
    x, y, radius = truth.spot
    assert 3.0 <= radius <= 5.0
    changed = changed_pixels(product, "spot", seed)
    assert len(changed) > 0
    distance = np.hypot(changed[:, 1] - x, changed[:, 0] - y)
    assert distance.max() <= radius + 1.5


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scratch_changes_only_pixels_along_the_line(product, seed):
    truth = synthetic.render_part(product, ("scratch",), seed).truth
    (x1, y1), (x2, y2) = truth.scratch
    assert 12.0 <= truth.scratch_length_mm <= 25.0
    assert math.hypot(x2 - x1, y2 - y1) * synthetic.MM_PER_PX == pytest.approx(truth.scratch_length_mm)
    changed = changed_pixels(product, "scratch", seed, threshold=10)
    assert len(changed) > 0
    # Distance from each changed pixel to the segment.
    p = changed[:, ::-1].astype(float)
    d = np.array([x2 - x1, y2 - y1])
    t = np.clip(((p - [x1, y1]) @ d) / (d @ d), 0, 1)
    nearest = np.array([x1, y1]) + t[:, None] * d
    assert np.hypot(*(p - nearest).T).max() <= 2.5


@pytest.mark.parametrize("product", PRODUCTS)
def test_defects_keep_clear_of_edges_and_holes(product):
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    for seed in range(20):
        truth = synthetic.render_part(product, ("spot", "scratch"), seed).truth
        points = [truth.spot[:2], *truth.scratch]
        for x, y in points:
            for hx, hy in truth.hole_centres_px:
                clearance_mm = math.hypot(x - hx, y - hy) * synthetic.MM_PER_PX
                assert clearance_mm >= geometry.hole_diameter_mm / 2 + synthetic.DEFECT_HOLE_CLEARANCE_MM


@pytest.mark.parametrize("product", PRODUCTS)
def test_missing_hole_fills_one_hole_with_plate(product):
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    truth = synthetic.render_part(product, ("missing_hole",), seed=4).truth
    assert len(truth.hole_centres_px) == len(geometry.hole_centres_mm) - 1
    changed = changed_pixels(product, "missing_hole", seed=4, threshold=60)
    x, y = truth.missing_hole_px
    radius_px = geometry.hole_diameter_mm * synthetic.PX_PER_MM / 2
    assert np.hypot(changed[:, 1] - x, changed[:, 0] - y).max() <= radius_px + 1.5
    assert len(changed) == pytest.approx(math.pi * radius_px**2, rel=0.1)


@pytest.mark.parametrize(
    ("defect", "length_change_mm", "width_change_mm"),
    [("oversize", 3.0, 0.0), ("undersize", 0.0, -3.0)],
)
@pytest.mark.parametrize("product", PRODUCTS)
def test_size_defects_change_the_plate_area(product, defect, length_change_mm, width_change_mm):
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    good = np.count_nonzero(synthetic.make_part_image(product, (), 5) > BRIGHT)
    bad = np.count_nonzero(synthetic.make_part_image(product, (defect,), 5) > BRIGHT)
    expected = (
        (geometry.length_mm + length_change_mm) * (geometry.width_mm + width_change_mm)
        - geometry.length_mm * geometry.width_mm
    ) * synthetic.PX_PER_MM**2
    assert bad - good == pytest.approx(expected, rel=0.05)


def test_empty_belt_has_no_plate():
    image = synthetic.make_part_image("bracket-a", ("empty",), seed=2)
    assert image.max() < BRIGHT


def test_empty_cannot_be_combined_with_other_defects():
    with pytest.raises(ValueError, match="empty"):
        synthetic.make_part_image("bracket-a", ("empty", "spot"))


def test_unknown_product_and_defect_are_rejected():
    with pytest.raises(ValueError, match="unknown product"):
        synthetic.make_part_image("nope")
    with pytest.raises(ValueError, match="unknown defect"):
        synthetic.make_part_image("bracket-a", ("dent",))


@pytest.mark.parametrize("product", PRODUCTS)
def test_template_is_a_dark_disk_of_the_hole_diameter(product):
    geometry = synthetic.PRODUCT_GEOMETRY[product]
    template = synthetic.make_template(product)
    diameter_px = geometry.hole_diameter_mm * synthetic.PX_PER_MM
    assert template.shape[0] == template.shape[1] == round(diameter_px * 1.8)
    assert np.count_nonzero(template < BRIGHT) == pytest.approx(math.pi * (diameter_px / 2) ** 2, rel=0.03)


def test_reference_block_has_the_requested_length():
    image = synthetic.make_reference_block(length_mm=60.0, mm_per_px=0.2, seed=1)
    assert image.shape == (480, 640)
    bright = np.count_nonzero(image > BRIGHT)
    assert bright == pytest.approx(60.0 * 30.0 / 0.2**2, rel=0.02)
    with pytest.raises(ValueError, match="does not fit"):
        synthetic.make_reference_block(length_mm=200.0, mm_per_px=0.2)


def test_written_samples_and_templates(tmp_path):
    samples = synthetic.write_samples(tmp_path / "samples")
    names = {p.name for p in samples}
    for product in PRODUCTS:
        for kind in ("good", "oversize", "undersize", "spot", "scratch", "missing_hole"):
            assert f"{product}_{kind}.png" in names
    assert "empty.png" in names
    assert all(p.stat().st_size < MAX_SAMPLE_BYTES for p in samples)

    templates = synthetic.write_templates(tmp_path / "products")
    assert {p.name for p in templates} == {f"{p}_hole.png" for p in PRODUCTS}
    assert all(p.parent.name == "templates" for p in templates)
