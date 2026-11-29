"""T3: product specs load from YAML and invalid values are rejected with a clear message."""

import shutil
from pathlib import Path

import pytest
import yaml

from qcinspect.specs import SpecError, load_product, load_products

PRODUCTS_DIR = Path(__file__).resolve().parents[2] / "products"


@pytest.fixture
def workdir(tmp_path):
    """A products directory with its templates, to edit freely."""
    shutil.copytree(PRODUCTS_DIR / "templates", tmp_path / "templates")
    return tmp_path


def write_spec(workdir, change=None, name="bracket-a.yaml"):
    """Write bracket-a.yaml with `change(data)` applied; returns the path."""
    data = yaml.safe_load((PRODUCTS_DIR / "bracket-a.yaml").read_text(encoding="utf-8"))
    if change:
        change(data)
    path = workdir / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_both_products_load():
    specs = load_products(PRODUCTS_DIR)
    assert set(specs) == {"bracket-a", "plate-b"}
    assert specs["bracket-a"].dimensions.length_mm.nominal == 80.0
    assert specs["plate-b"].dimensions.length_mm.tolerance == 0.8
    assert specs["bracket-a"].features[0].expected_count == 2
    assert specs["plate-b"].features[0].expected_count == 4


def test_template_is_loaded_once_as_grey_array_and_not_serialised():
    spec = load_product(PRODUCTS_DIR / "bracket-a.yaml")
    template = spec.features[0].template_image
    assert template.ndim == 2
    assert template.shape == (72, 72)
    dumped = spec.model_dump()
    assert "template_image" not in dumped["features"][0]
    assert "template_path" not in dumped["features"][0]


def test_template_path_is_relative_to_the_spec_file(workdir, monkeypatch):
    monkeypatch.chdir(workdir.parent)  # a different working directory must not matter
    spec = load_product(write_spec(workdir))
    assert spec.features[0].template_path == (workdir / "templates" / "bracket-a_hole.png").resolve()


@pytest.mark.parametrize(
    ("change", "field", "message"),
    [
        (lambda d: d["calibration"].update(mm_per_px=0), "calibration.mm_per_px", "greater than 0"),
        (lambda d: d["calibration"].update(mm_per_px=-0.2), "calibration.mm_per_px", "greater than 0"),
        (lambda d: d["preprocess"].update(blur_kernel=4), "preprocess.blur_kernel", "odd integer >= 3"),
        (lambda d: d["preprocess"].update(blur_kernel=1), "preprocess.blur_kernel", "odd integer >= 3"),
        (
            lambda d: d["surface"].update(adaptive_block_size=30),
            "surface.adaptive_block_size",
            "odd integer >= 3",
        ),
        (
            lambda d: d["surface"].update(adaptive_block_size=1),
            "surface.adaptive_block_size",
            "odd integer >= 3",
        ),
        (
            lambda d: d["dimensions"]["length_mm"].update(tolerance=-1.0),
            "dimensions.length_mm.tolerance",
            "greater than 0",
        ),
        (
            lambda d: d["dimensions"]["width_mm"].update(tolerance=0),
            "dimensions.width_mm.tolerance",
            "greater than 0",
        ),
        (
            lambda d: d["dimensions"]["length_mm"].update(nominal=0),
            "dimensions.length_mm.nominal",
            "greater than 0",
        ),
        (lambda d: d["features"][0].update(min_score=0), "features.0.min_score", "greater than 0"),
        (lambda d: d["features"][0].update(min_score=1.2), "features.0.min_score", "less than or equal to 1"),
        (
            lambda d: d["features"][0].update(expected_count=0),
            "features.0.expected_count",
            "greater than or equal to 1",
        ),
        (
            lambda d: d["features"][0].update(template="templates/missing.png"),
            "features.0",
            "template file not found",
        ),
        (
            lambda d: d["surface"].update(opening_max_area_mm2=20),
            "surface",
            "opening_max_area_mm2 must exceed",
        ),
        (
            lambda d: d["surface"].update(opening_min_circularity=1.5),
            "surface.opening_min_circularity",
            "less than or equal to 1",
        ),
        (
            lambda d: d["surface"].pop("opening_max_area_mm2"),
            "surface.opening_max_area_mm2",
            "Field required",
        ),
        (lambda d: d.pop("surface"), "surface", "Field required"),
        (lambda d: d["part"].update(min_part_area=5), "part.min_part_area", "Extra inputs"),
    ],
)
def test_invalid_spec_is_rejected_with_file_and_field(workdir, change, field, message):
    path = write_spec(workdir, change)
    with pytest.raises(SpecError) as error:
        load_product(path)
    assert str(path) in str(error.value)
    assert field in str(error.value)
    assert message in str(error.value)


@pytest.mark.parametrize("value", [".inf", ".nan"])
def test_infinite_or_nan_values_are_rejected(workdir, value):
    # An infinite tolerance could never fail the dimensions check.
    path = write_spec(workdir)
    path.write_text(
        path.read_text(encoding="utf-8").replace("tolerance: 1.0", f"tolerance: {value}", 1), encoding="utf-8"
    )
    with pytest.raises(SpecError, match=r"dimensions\.length_mm\.tolerance.*finite number"):
        load_product(path)


def test_unreadable_template_image_is_rejected(workdir):
    (workdir / "templates" / "bracket-a_hole.png").write_bytes(b"not an image")
    with pytest.raises(SpecError, match="not a readable image"):
        load_product(write_spec(workdir))


def test_malformed_yaml_and_missing_file_are_rejected(workdir):
    broken = workdir / "broken.yaml"
    broken.write_text("product_id: [unclosed", encoding="utf-8")
    with pytest.raises(SpecError, match="invalid YAML"):
        load_product(broken)
    with pytest.raises(SpecError, match="cannot read spec file"):
        load_product(workdir / "absent.yaml")


def test_duplicate_product_id_is_rejected(workdir):
    write_spec(workdir, name="a.yaml")
    write_spec(workdir, name="b.yaml")
    with pytest.raises(SpecError, match=r"duplicate product_id 'bracket-a'.*a\.yaml"):
        load_products(workdir)


def test_missing_products_directory_is_rejected(tmp_path):
    with pytest.raises(SpecError, match="products directory not found"):
        load_products(tmp_path / "nope")
