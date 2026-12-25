"""The one shape every measurement returns."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from noise_analyzer.readings import READINGS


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
    """A reading with its expected scatter and the checks it depends on.

    `value` is None when the image cannot give the reading at all, for example a
    ratio whose denominator is zero. `spread` is one standard deviation of the
    reading from chance alone; it says nothing about bias, which is what the
    checks are for. `blind_spots` lists what the checks cannot see, so a reading
    with every check passed is still not a guarantee.
    """

    name: str
    value: float | None
    unit: str
    spread: float | None = None
    checks: tuple[Check, ...] = ()
    details: Mapping[str, float | int | str | None] = field(default_factory=dict)
    blind_spots: tuple[str, ...] = ()

    @property
    def version(self) -> int | None:
        """The reading's version in the table of readings (None for a name not in it)."""
        entry = READINGS.get(self.name)
        return None if entry is None else entry.version

    @property
    def use(self) -> str | None:
        """ "steer" when a model can be trained on the reading, "judge" when it only scores."""
        entry = READINGS.get(self.name)
        return None if entry is None else entry.use

    @property
    def use_reason(self) -> str | None:
        """One sentence on why the reading can steer or only judge."""
        entry = READINGS.get(self.name)
        return None if entry is None else entry.reason

    @property
    def checks_passed(self) -> bool:
        """True when there is a reading and no check failed."""
        return self.value is not None and all(c.passed for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "use": self.use,
            "use_reason": self.use_reason,
            "value": self.value,
            "unit": self.unit,
            "spread": self.spread,
            "checks_passed": self.checks_passed,
            "checks": [c.to_dict() for c in self.checks],
            "details": dict(self.details),
            "blind_spots": list(self.blind_spots),
        }
