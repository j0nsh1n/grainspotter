"""Ripples that the test picture added to its reference (`ringing_added`).

The same edge sides as the test picture's own reading (`ringing`: same places, same lines), read
in the reference moved to the test picture's place and scaled by the measured gain: u_x(t) =
s * g * (x_s - line) / a, with the line and a the test picture's own. The test picture's u less
the reference's gives u_d(t), the ripples that the test picture has and the reference lacks; the
block medians, the mean over blocks and the swings are worked out on it as for one picture. A line
of the scene that runs beside an edge is in both pictures and cancels.

When only the reference rings, the difference shows its ripples with the sign turned. When the
difference holds the shape of a sharp cut (`ringing`), the sign of its share says whose the ripples
are: positive, the test picture's, and they count; negative, the reference's, and the value is 0
with `reference_rings_more`. Gaussian blur in either picture adds nothing to that share, and a
difference that motion blur, defocus or a coarser cut explains better does not hold the shape.

Where the difference has two or more swings and not that shape, the pictures' own profiles decide.
The ripples count when the test picture's own profile at the same places rings and is stronger than
the reference's (0 for a profile that does not ring). When the reference's own rings and the test
picture's does not or less, the details say `reference_rings_more`. When neither rings, the sign
cannot be told: the value is 0, the details say `whose_ripples_unknown` and the check
`ripples_have_an_owner` fails.

A place whose box in the reference is not all inside the compared area, or holds a pixel that is
not usable (no value, or within the resampling kernel's reach of a hole), is left out. So is a side
where over 10% of the reference's pixels in bins 0 to 11 are pinned or piled, as in one picture.
"""

from dataclasses import dataclass

import numpy as np

from noise_analyzer.result import Check, Result
from noise_analyzer.ringing import (
    BINS,
    BLIND_SPOTS,
    BLOCK,
    HALF,
    INVALID,
    MAX_PINNED,
    NEAR_BINS,
    NEED,
    NOT_ENOUGH,
    PINNED,
    UNIT,
    Profile,
    Ringing,
    detrended,
    edge_checks,
    halo_of,
    left_out_list,
    profile_bins,
    profile_details,
    profile_list,
    read_profile,
    toward,
    value_of,
)

ADDED_RINGING_NAME = "ringing_added"

ADDED_RINGING_BLIND_SPOTS = (
    *BLIND_SPOTS,
    "ripples that the reference has and the test picture lost are not counted: the difference "
    "shows them with the opposite sign and the reading is 0 (reference_rings_more)",
    "ripples that come from enlarging the test picture are listed as added too: the reading does "
    "not know where they come from",
    "two different motion or lens blurs in the two pictures, one of them 18 pixels wide or more, "
    "can differ by the shape of a ripple (9 of 465 pairs tried did)",
    "a shift or a resampling error that moves the reference by a fraction of a pixel leaves the "
    "edge in the difference and can look like a ripple",
)

RULE = (
    "the same edge sides as `ringing`, with the reference (moved to the test picture's place, "
    "times the gain) read at the same lines; the mean edge of the test picture less that of the "
    "reference is searched for ripples as one picture's is; the sign of a sharp cut's shape in it "
    "says whose the ripples are; without that shape they count as added only when the test "
    "picture's own mean edge at those places rings and is stronger than the reference's; when "
    "neither picture's own mean edge rings, they are named and not counted"
)

ADDED_RINGING_NO_SHIFT = (
    "the shift could not be read along both axes, so the reference was not moved to the test "
    "picture's place and its edges would stay in the difference"
)


@dataclass(frozen=True)
class AddedRinging:
    """The mean edge of the test picture, of the reference and of their difference at the same
    sides; the sides kept, why places were left out and the gain used."""

    test: Profile | None
    reference: Profile | None
    difference: Profile | None
    sides: int
    left_out: dict[str, int]
    gain: float

    @property
    def strength(self) -> float:
        """The strength of the ripples of the difference, of either picture; 0 for none."""
        return 0.0 if self.difference is None else self.difference.ripple_strength

    @property
    def rings(self) -> bool:
        d = self.difference
        return d is not None and (d.swings >= 2 or d.shape.found)

    @property
    def test_rings_more(self) -> bool:
        """The ripples of the difference are the test picture's: by the sign of a sharp cut's
        shape, or else because its own edge rings and beats the reference's."""
        if self.difference is not None and self.difference.shape.found:
            return self.difference.shape.share > 0
        if self.test is None or not self.test.rings:
            return False
        return self.reference is None or value_of(self.test) > value_of(self.reference)

    @property
    def reference_rings_more(self) -> bool:
        """The ripples of the difference are the reference's: by the sign of a sharp cut's shape,
        or else because its own edge rings, and the test picture's does not or less."""
        d = self.difference
        if d is None or not self.rings or self.test_rings_more:
            return False
        return d.shape.found or (self.reference is not None and value_of(self.reference) > 0)

    @property
    def whose_ripples_unknown(self) -> bool:
        """The difference shows ripples, and neither their sign nor a picture's own edge says
        whose they are."""
        return self.rings and not self.test_rings_more and not self.reference_rings_more

    @property
    def value(self) -> float | None:
        if self.difference is None:
            return None
        return self.strength if self.rings and self.test_rings_more else 0.0


def ringing_added(
    found: Ringing,
    x_s: np.ndarray,
    usable: np.ndarray,
    limited: np.ndarray,
    gain: float,
    row0: int,
    column0: int,
) -> AddedRinging:
    """The reference at the places of `found`. `x_s` is the reference moved to the test picture's
    place, on the scale where full scale is 1. `usable` marks the pixels that hold a value and
    `limited` those where the reference is pinned or piled at a limit. All three are of the
    compared area, whose first pixel is the test picture's (`row0`, `column0`)."""
    why: dict[str, int] = {}
    x = np.where(np.isfinite(x_s), x_s, 0.0) * 255.0
    flags = (~usable | ~np.isfinite(x_s)).astype(np.uint8) * INVALID
    flags |= limited.astype(np.uint8) * PINNED
    places, sides = found.places, found.sides
    count = places.rows.size
    means = np.zeros((count, BINS))
    clipped = np.zeros((count, 2), dtype=bool)
    ok = np.ones(count, dtype=bool)
    for start in range(0, count, 64):
        part = slice(start, start + 64)
        with np.errstate(all="ignore"):
            bins = profile_bins(
                x,
                flags,
                places.rows[part] - row0,
                places.columns[part] - column0,
                places.theta[part],
                places.shift[part],
            )
        outside = bins.count.min(1) < HALF
        holes = ~outside & (bins.invalid > 0)
        for reason, bad in (
            ("reference outside the compared area", outside),
            ("reference pixel not usable", holes),
        ):
            if bad.any():
                why[reason] = why.get(reason, 0) + int(bad.sum())
        ok[part] = ~(outside | holes)
        means[part] = bins.mean
        for s in (-1, 1):
            near = toward(bins.pinned, s)[:, :NEAR_BINS].sum(1)
            seen = toward(bins.count, s)[:, :NEAR_BINS].sum(1)
            clipped[part, (s + 1) // 2] = near > MAX_PINNED * seen
    keep = ok[sides.place]
    at_limit = keep & clipped[sides.place, (sides.sign + 1) // 2]
    if at_limit.any():
        why["reference pinned or piled"] = int(at_limit.sum())
    keep &= ~at_limit
    u = sides.u[keep]
    blocks = sides.block[keep]
    reference = np.zeros_like(u)
    place, sign = sides.place[keep], sides.sign[keep]
    for s in (-1, 1):
        chosen = sign == s
        reference[chosen] = (
            gain * detrended(toward(means[place[chosen]], s), places.height[place[chosen]], s)[0]
        )
    return AddedRinging(
        read_profile(u, blocks),
        read_profile(reference, blocks),
        read_profile(u - reference, blocks),
        int(u.shape[0]),
        why,
        gain,
    )


def ringing_added_reading(
    found: AddedRinging | None, checks: tuple[Check, ...], reason: str | None = None
) -> Result:
    """The reading `ringing_added`: the strength of the ripples the test picture has that its
    reference lacks, a fraction of the edge height. `found` is None, and `reason` says why, when
    the reference was not moved to the test picture's place: there is then no value."""
    details: dict[str, float | int | str | None | list] = {"rule": RULE}
    if found is None:
        details["reason"] = reason
        return Result(
            ADDED_RINGING_NAME, None, UNIT, None, checks, details, ADDED_RINGING_BLIND_SPOTS
        )
    own, theirs = found.test, found.reference
    details.update(
        {
            "edge_sides_used": found.sides,
            "left_out": left_out_list(found.left_out),
            "gain_used": found.gain,
            "test_swings": None if own is None else own.swings,
            "test_strength": None if own is None else value_of(own),
            "reference_swings": None if theirs is None else theirs.swings,
            "reference_strength": None if theirs is None else value_of(theirs),
            "reference_rings_more": found.reference_rings_more,
            "whose_ripples_unknown": found.whose_ripples_unknown,
            "test_halo_strength": None if own is None else halo_of(own),
            "reference_halo_strength": None if theirs is None else halo_of(theirs),
        }
    )
    details.update(profile_details(found.difference))
    checks = (*checks, *edge_checks(found.difference, difference=True))
    if found.difference is None:
        details["reason"] = NOT_ENOUGH.format(need=NEED, block=BLOCK)
    else:
        details["difference_strength"] = found.strength
        checks += (
            Check(
                "ripples_have_an_owner",
                not found.whose_ripples_unknown,
                "the difference of the two mean edges has no ripples, or their sign or one of "
                "the two pictures' own mean edge says whose they are",
                float(found.difference.swings),
            ),
        )
    return Result(
        ADDED_RINGING_NAME, found.value, UNIT, None, checks, details, ADDED_RINGING_BLIND_SPOTS
    )


def ringing_added_block(found: AddedRinging) -> dict:
    """The `ringing_added` entry of the difference map: the mean edge of the test picture, of the
    reference at the same lines and of their difference."""

    def listed(p: Profile | None):
        return None if p is None else profile_list(p)

    return {
        "unit": UNIT,
        "difference_profile": listed(found.difference),
        "test_profile": listed(found.test),
        "reference_profile": listed(found.reference),
        "edge_sides_used": found.sides,
        "gain_used": found.gain,
        "reference_rings_more": found.reference_rings_more,
        "rule": RULE,
        "note": "as the profile of `ringing`, for the same edge sides: the test picture's own, "
        "the reference's (times the gain) and the first less the second",
    }
