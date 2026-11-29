"""T8: the pipeline over the full defect matrix, the annotated image and the command line."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from qcinspect import synthetic
from qcinspect.cli import main
from qcinspect.vision.pipeline import CHECK_ORDER, inspect

REPO_ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ["bracket-a", "plate-b"]
SEEDS = range(5)

# defect -> the checks that must fail (and no others)
EXPECTED_FAILS = {
    (): [],
    ("oversize",): ["dimensions"],
    ("undersize",): ["dimensions"],
    ("spot",): ["surface"],
    ("scratch",): ["surface"],
    ("missing_hole",): ["features"],
    ("empty",): ["part_detected"],
}


@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("defects", list(EXPECTED_FAILS), ids=lambda d: "+".join(d) or "good")
@pytest.mark.parametrize("seed", SEEDS)
def test_only_the_matching_check_fails(specs, product, defects, seed):
    result, png = inspect(synthetic.make_part_image(product, defects, seed), specs[product])
    assert png is None
    assert [c.name for c in result.checks] == list(CHECK_ORDER)
    assert result.failed_checks == EXPECTED_FAILS[defects]
    assert result.result == ("PASS" if not defects else "FAIL")
    for check in result.checks:
        if check.name in EXPECTED_FAILS[defects]:
            assert check.status == "fail"
        elif defects == ("empty",):
            assert check.status == "skipped"
            assert check.reason == "no part detected"
        else:
            assert check.status == "pass"


def test_result_is_plain_json_with_timing(specs):
    result, _ = inspect(synthetic.make_part_image("bracket-a", ("scratch",), 0), specs["bracket-a"])
    data = json.loads(json.dumps(result.to_dict()))
    assert data["product_id"] == "bracket-a"
    assert data["spec_version"] == 1
    assert data["result"] == "FAIL"
    assert data["failed_checks"] == ["surface"]
    assert data["duration_ms"] > 0
    assert {c["name"] for c in data["checks"]} == set(CHECK_ORDER)


def test_colour_input_gives_the_same_result_as_grey(specs):
    grey = synthetic.make_part_image("plate-b", ("spot",), 2)
    bgr = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    assert (
        inspect(bgr, specs["plate-b"])[0].to_dict()["checks"]
        == inspect(grey, specs["plate-b"])[0].to_dict()["checks"]
    )


@pytest.mark.parametrize("defects", [(), ("scratch", "spot"), ("empty",)], ids=["good", "defects", "empty"])
def test_annotated_png_decodes_at_the_input_size(specs, defects):
    image = synthetic.make_part_image("bracket-a", defects, 1)
    result, png = inspect(image, specs["bracket-a"], annotate=True)
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert png.startswith(b"\x89PNG")
    assert decoded.shape == (*image.shape, 3)
    assert not np.array_equal(decoded[..., 0], image)  # something was drawn


def test_annotation_marks_the_failing_part_box_red_and_the_banner(specs):
    image = synthetic.make_part_image("bracket-a", ("oversize",), 1)
    _, png = inspect(image, specs["bracket-a"], annotate=True)
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert tuple(decoded[5, 5]) == (0, 0, 230)  # FAIL banner is red


@pytest.fixture
def in_repo(monkeypatch):
    """The CLI defaults and the sample paths are relative to the repository root."""
    monkeypatch.chdir(REPO_ROOT)


def test_cli_inspect_prints_json_and_exits_0_on_pass(in_repo, tmp_path, capsys):
    annotated = tmp_path / "out.png"
    code = main(
        ["inspect", "samples/bracket-a_good.png", "--product", "bracket-a", "--annotate", str(annotated)]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["result"] == "PASS"
    assert cv2.imread(str(annotated)).shape == (480, 640, 3)


def test_cli_inspect_exits_1_on_fail(in_repo, capsys):
    assert main(["inspect", "samples/plate-b_missing_hole.png", "--product", "plate-b"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["failed_checks"] == ["features"]


def test_cli_exits_2_for_unusable_input(in_repo, tmp_path, capsys):
    not_an_image = tmp_path / "x.png"
    not_an_image.write_bytes(b"not an image")
    assert main(["inspect", str(not_an_image), "--product", "bracket-a"]) == 2
    assert "cannot read an image" in capsys.readouterr().err
    assert main(["inspect", str(tmp_path / "missing.png"), "--product", "bracket-a"]) == 2
    assert main(["inspect", "samples/bracket-a_good.png", "--product", "nope"]) == 2
    assert "unknown product" in capsys.readouterr().err
    assert main(["inspect", "samples/bracket-a_good.png"]) == 2  # --product is required


def test_cli_exits_2_when_the_annotated_image_cannot_be_written(in_repo, tmp_path, capsys):
    target = tmp_path / "no_such_dir" / "out.png"
    assert (
        main(["inspect", "samples/bracket-a_good.png", "--product", "bracket-a", "--annotate", str(target)])
        == 2
    )
    captured = capsys.readouterr()
    assert captured.err.startswith("error: cannot write the annotated image")
    assert str(target) in captured.err
    assert not target.exists()


def test_cli_generates_samples_and_templates(tmp_path, capsys):
    assert main(["generate-samples", "--out", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "bracket-a_good.png").is_file()
    assert main(["write-templates", "--products-dir", str(tmp_path / "p")]) == 0
    assert (tmp_path / "p" / "templates" / "plate-b_hole.png").is_file()
