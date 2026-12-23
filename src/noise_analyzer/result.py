"""The one shape every measurement returns."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Check:
    """One assumption a reading depends on, and whether it held."""

    name: str
    passed: bool
    note: str
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "value": self.value, "note": self.note}


@dataclass(frozen=True)
class Result:
    """A reading with its expected scatter and the checks that say whether to trust it.

    `value` is None when the image cannot give the reading at all, for example a
    ratio whose denominator is zero. `spread` is one standard deviation of the
    reading from chance alone; it says nothing about bias, which is what the
    checks are for.
    """

    name: str
    value: float | None
    unit: str
    spread: float | None = None
    checks: tuple[Check, ...] = ()
    details: Mapping[str, float | int | str] = field(default_factory=dict)

    @property
    def reliable(self) -> bool:
        return self.value is not None and all(c.passed for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "spread": self.spread,
            "reliable": self.reliable,
            "checks": [c.to_dict() for c in self.checks],
            "details": dict(self.details),
        }
