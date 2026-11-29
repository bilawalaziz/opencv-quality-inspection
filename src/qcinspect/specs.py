"""Product inspection specs: Pydantic models and the YAML loader.

Specs live outside `qcinspect.vision` because they read files. The checks receive the validated
`ProductSpec` and only read its attributes. Every length is in mm; the one px-to-mm conversion is
`calibration.mm_per_px`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)


class SpecError(ValueError):
    """A product spec file is missing, malformed or invalid. The message names the file and field."""


def _odd_kernel(value: int) -> int:
    if value < 3 or value % 2 == 0:
        raise ValueError("must be an odd integer >= 3")
    return value


class _Section(BaseModel):
    # A misspelt key would silently fall back to a default; reject it instead. inf or NaN would make
    # a threshold or tolerance impossible to fail, so floats must be finite.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Calibration(_Section):
    mm_per_px: float = Field(gt=0)


class Preprocess(_Section):
    blur_kernel: int
    morph_kernel: int = 3  # structuring element for the opening/closing of binary images

    _check_kernels = field_validator("blur_kernel", "morph_kernel")(_odd_kernel)


class Part(_Section):
    min_part_area_mm2: float = Field(gt=0)
    # Otsu always splits an image in two; without this a bare belt with uneven lighting would
    # be "split" into a bright and a dark half. The part must stand out at least this much.
    min_contrast: float = Field(default=60.0, gt=0, le=255)


class Dimension(_Section):
    nominal: float = Field(gt=0)
    tolerance: float = Field(gt=0)


class Dimensions(_Section):
    length_mm: Dimension
    width_mm: Dimension


class Surface(_Section):
    adaptive_block_size: int
    adaptive_c: float = Field(gt=0)
    edge_margin_mm: float = Field(ge=0)
    hole_margin_mm: float = Field(default=0.6, ge=0)  # growth of hole masks: hole rims are blurred
    ignore_openings_larger_than_mm2: float = Field(gt=0)
    # A designed hole is round and of a known size range; a larger or elongated dark region is a defect.
    opening_max_area_mm2: float = Field(gt=0)
    opening_min_circularity: float = Field(gt=0, le=1)
    min_defect_area_mm2: float = Field(gt=0)
    scratch_min_aspect_ratio: float = Field(ge=1)

    _check_block_size = field_validator("adaptive_block_size")(_odd_kernel)

    @model_validator(mode="after")
    def _opening_area_range_is_not_empty(self) -> Surface:
        if self.opening_max_area_mm2 <= self.ignore_openings_larger_than_mm2:
            raise ValueError("opening_max_area_mm2 must exceed ignore_openings_larger_than_mm2")
        return self


class Feature(_Section):
    name: str = Field(min_length=1)
    template: str = Field(min_length=1)  # as written in the YAML, relative to the spec file
    expected_count: int = Field(ge=1)
    min_score: float = Field(gt=0, le=1)
    # Filled in when the spec is loaded from a file; not part of the spec's serialised form.
    template_path: Path | None = Field(default=None, exclude=True)
    template_image: np.ndarray | None = Field(default=None, exclude=True)

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _load_template(self, info: ValidationInfo) -> Feature:
        base_dir = (info.context or {}).get("base_dir")
        if base_dir is None:
            return self  # a spec built in code supplies template_image itself
        path = (Path(base_dir) / self.template).resolve()
        if not path.is_file():
            raise ValueError(f"template file not found: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"template file is not a readable image: {path}")
        self.template_path = path
        self.template_image = image
        return self


class ProductSpec(_Section):
    product_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)
    version: int = Field(ge=1)
    description: str = ""
    calibration: Calibration
    preprocess: Preprocess
    part: Part
    dimensions: Dimensions
    surface: Surface
    features: list[Feature] = Field(min_length=1)

    @model_validator(mode="after")
    def _feature_names_are_unique(self) -> ProductSpec:
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        return self


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors():
        field = ".".join(str(p) for p in item["loc"]) or "(spec)"
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{field}: {message}")
    return "; ".join(parts)


def load_product(path: Path | str) -> ProductSpec:
    """Load and validate one product spec; the template image is read now, once."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SpecError(f"{path}: cannot read spec file: {exc.strerror or exc}") from exc
    except yaml.YAMLError as exc:
        raise SpecError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SpecError(f"{path}: the spec must be a YAML mapping")
    try:
        return ProductSpec.model_validate(data, context={"base_dir": path.parent})
    except ValidationError as exc:
        raise SpecError(f"{path}: {_describe(exc)}") from exc


def load_products(directory: Path | str) -> dict[str, ProductSpec]:
    """Load every `*.yaml` spec in a directory, keyed by product_id. A duplicate id is an error."""
    directory = Path(directory)
    if not directory.is_dir():
        raise SpecError(f"{directory}: products directory not found")
    specs: dict[str, ProductSpec] = {}
    sources: dict[str, Path] = {}
    for path in sorted(directory.glob("*.yaml")):
        spec = load_product(path)
        if spec.product_id in specs:
            first = sources[spec.product_id]
            raise SpecError(f"{path}: duplicate product_id {spec.product_id!r}, already defined in {first}")
        specs[spec.product_id] = spec
        sources[spec.product_id] = path
    return specs
