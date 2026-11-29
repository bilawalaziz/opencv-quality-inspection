"""Result types shared by the checks and the pipeline.

Measurements hold plain floats, ints, strings and lists only, so a result converts to JSON as it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CheckStatus = Literal["pass", "fail", "skipped"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    reason: str
    measurements: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "measurements": self.measurements,
        }


@dataclass(frozen=True)
class InspectionResult:
    product_id: str
    spec_version: int
    result: Literal["PASS", "FAIL"]
    checks: list[CheckResult]
    duration_ms: float

    @property
    def failed_checks(self) -> list[str]:
        return [check.name for check in self.checks if check.status == "fail"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "spec_version": self.spec_version,
            "result": self.result,
            "failed_checks": self.failed_checks,
            "checks": [check.to_dict() for check in self.checks],
            "duration_ms": round(self.duration_ms, 2),
        }
