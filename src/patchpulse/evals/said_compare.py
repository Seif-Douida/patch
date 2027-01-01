"""Whether the counter answers the same when a request holds several reviews (agent/said.py).

Google limits requests that look alike, so asking about several reviews at once is faster. It could
also mix reviews up, or read the last ones less well. `compare` puts a development run made that way
beside the one that asked about every review alone, on the same sentences and the same reviews.

The marks were written on 26 December 2026, before any answer about several reviews. They say that
the two ways are close, not which one is right: a separate reader judges that, on the test games.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from patchpulse.agent.said import COMMON, ON_PAGE, SHOWN
from patchpulse.evals.said import Check

SHARED_YES = 85  # %, at least
POINTS = 5  # about what counting 500 reviews instead of all of them can move a number by
MOVED = 10  # % of the numbers that move by more, at most
LEAN = 2  # points, at most, on average
OTHER_FATE = 10  # % of the sentences, at most
PLACE = 3  # points, at most


def compare(
    one: Sequence[Mapping[str, Any]],
    several: Sequence[Mapping[str, Any]],
    answers_one: Mapping[str, Mapping[str, Any]],
    answers_several: Mapping[str, Mapping[str, Any]],
    *,
    order: Mapping[str, Sequence[int]],
    together: int,
) -> list[Check]:
    """`one` and `several` are the runs' sections, with each review's answers by period and
    sentence. `order` holds a period's reviews as they were asked about, `together` a request."""
    left, right = _sentences(one), _sentences(several)
    if set(left) != set(right):
        raise ValueError("the two runs don't have the same sentences")
    moves = [
        right[key][side] - left[key][side]
        for key in left
        for side in ("share", "before")
        if left[key][side] is not None and right[key][side] is not None
    ]
    moved = sum(abs(move) > POINTS for move in moves)
    other = sum(
        (left[key]["outcome"] in ON_PAGE) != (right[key]["outcome"] in ON_PAGE) for key in left
    )
    lean = mean(moves) if moves else 0.0

    both = either = 0
    pairs = [0] * together  # by place in the request, on the reviews both runs answered
    extra = [0] * together
    for period, ids in order.items():
        for text, alone in answers_one.get(period, {}).items():
            with_others = answers_several[period][text]
            yes, yes_too = set(alone["yes"]), set(with_others["yes"])
            answered = (yes | set(alone["no"])) & (yes_too | set(with_others["no"]))
            both += len(yes & yes_too)
            either += len(yes & answered) + len(yes_too & answered)
            for n, review_id in enumerate(ids):
                if review_id in answered:
                    pairs[n % together] += 1
                    extra[n % together] += (review_id in yes_too) - (review_id in yes)
    places = [
        100 * more / asked if asked else 0.0 for more, asked in zip(extra, pairs, strict=True)
    ]
    worst = max(range(together), key=lambda n: abs(places[n]))

    return [
        _share("Yeses both ways give", 2 * both, either, SHARED_YES, at_least=True),
        _share(f"A number moves by more than {POINTS}", moved, len(moves), MOVED, at_least=False),
        Check("Lean", f"{lean:+.1f} in 100", f"within {LEAN}", abs(lean) <= LEAN),
        _share("A sentence is shown one way only", other, len(left), OTHER_FATE, at_least=False),
        Check(
            "The worst place in a request",
            f"{places[worst]:+.1f} in 100 (review {worst + 1})",
            f"within {PLACE}",
            abs(places[worst]) <= PLACE,
        ),
    ]


def _sentences(sections: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], Mapping[str, Any]]:
    """The sentences that were counted, by period."""
    return {
        (section["period"], s["text"]): s
        for section in sections
        for s in section["sentences"]
        if s["outcome"] in (SHOWN, COMMON, "same", "extra", "rare", "not_new")
    }


def _share(what: str, n: int, of: int, mark: int, *, at_least: bool) -> Check:
    percent = 100 * n / of if of else 0.0
    return Check(
        what,
        f"{percent:.0f} in 100",
        f"at {'least' if at_least else 'most'} {mark}",
        of > 0 and (percent >= mark if at_least else percent <= mark),
    )


def render_together(checks: Sequence[Check], *, together: int, periods: int, reviews: int) -> str:
    """The public report."""
    close = all(c.passed for c in checks)
    return "\n".join(
        [
            f"# What players say: {together} reviews in one request",
            "",
            f"{'Close enough' if close else 'Not close enough'} to asking about each review alone, "
            f"on {periods} periods and {reviews:,} reviews of the development games.",
            "",
            "| Check | Result | Needed | |",
            "|---|---|---|---|",
            *(
                f"| {c.what} | {c.got} | {c.needed} | {'pass' if c.passed else 'fail'} |"
                for c in checks
            ),
            "",
            "This says how alike the two ways are, not which one is right.",
            "",
        ]
    )
