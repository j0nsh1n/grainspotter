"""The one shape every measurement returns."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from noise_analyzer.checks import failed_of, kind_of
from noise_analyzer.readings import READINGS

# A detail is a number, a text, nothing, or a list of entries of such values (the limit of the
# weakest wave found, band by band).
Detail = float | int | str | list[dict[str, float | int | str | None]] | None


@dataclass(frozen=True)
class Check:
    """One assumption a reading depends on, and whether it held."""

    name: str
    passed: bool
    note: str
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": kind_of(self.name),
            "passed": self.passed,
            "value": self.value,
            "note": self.note,
        }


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
    details: Mapping[str, Detail] = field(default_factory=dict)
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
    def may_be_wrong(self) -> tuple[str, ...]:
        """The failed checks that say the number may be wrong: something the reading assumes does
        not hold here (checks of the kind "wrong" in the table of checks)."""
        return failed_of(self.checks, "wrong")

    @property
    def could_hide(self) -> tuple[str, ...]:
        """The failed checks that say the number is right as far as it goes but that the picture
        has places or strengths where a fault of this kind would not show (kind "hide")."""
        return failed_of(self.checks, "hide")

    @property
    def checks_passed(self) -> bool:
        """True when there is a reading and no check of the kind "number may be wrong" failed.
        A failed check of the kind "could hide something" does not count here: see `could_hide`."""
        return self.value is not None and not self.may_be_wrong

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
            "could_hide": list(self.could_hide),
            "checks": [c.to_dict() for c in self.checks],
            "details": dict(self.details),
            "blind_spots": list(self.blind_spots),
        }
