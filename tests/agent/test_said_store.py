"""Which sections the night writes and the site shows (agent/said_store.py), and where it reads the
reviews (agent/search.py). Every review here is invented."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fixtures import GAME, PATCH_DAY, game_data, make_bundle, sample_verdict
from qdrant_client import models

from patchpulse.agent.said import SAID_VERSION, Counted, Days, Found, Point, Said, Sample, period
from patchpulse.agent.said_live import IndexReviews
from patchpulse.agent.said_store import StoredSaid, evidence, falls, sections, still_due
from patchpulse.agent.verdict import fell

RISE = sample_verdict().model_copy(update={"before": 65, "after": 85})
SAID = Said(
    version=SAID_VERSION,
    points=(Point(text="The game crashes when a mission starts.", share=35, before=4),),
    counted=500,
    total=4_772,
    counted_before=151,
    total_before=151,
)


def stored(horizon: int = 14, **changes: Any) -> dict[tuple[str, int], StoredSaid]:
    row = StoredSaid(
        bundle_id="p1",
        horizon=horizon,
        run_id=60,
        window=(PATCH_DAY, PATCH_DAY + timedelta(days=horizon - 1)),
        said=SAID,
    )
    return {("p1", horizon): replace(row, **changes)}


def test_only_a_clear_fall_is_one() -> None:
    assert fell(sample_verdict())
    assert fell(sample_verdict("back", "Back to its usual level"))
    assert not fell(RISE)
    assert not fell(sample_verdict("none", "No clear change"))
    assert not fell(sample_verdict().model_copy(update={"before": None}))


def test_a_period_counts_every_review_but_awards_week_when_asked() -> None:
    days = game_data(date(2025, 11, 1)).days
    first, last = date(2025, 11, 20), date(2025, 12, 10)

    whole, ordinary = (period(days, first, last, awards=kept) for kept in (True, False))

    assert (whole.first, whole.last) == (first, last)
    assert whole.reviews == sum(d.totals for d in days if first <= d.date <= last)
    assert whole.positives == sum(d.positives for d in days if first <= d.date <= last)
    assert 0 < ordinary.reviews < whole.reviews


def test_the_falls_of_tonight_with_their_days() -> None:
    bundle = make_bundle()

    (fall,) = falls(bundle, {"p1": sample_verdict(), "p0": RISE})

    assert (fall.bundle_id, fall.horizon, fall.game, fall.appid) == ("p1", 14, "Helldivers 2", GAME)
    assert (fall.window.first, fall.window.last) == (PATCH_DAY, PATCH_DAY + timedelta(days=13))
    assert fall.before.last == PATCH_DAY - timedelta(days=1)
    assert fall.window.reviews > fall.window.positives > 0
    assert not fall.before.awards
    assert falls(bundle, {"p1": RISE}) == []


def test_the_latest_falls_come_first() -> None:
    both = {"p0": sample_verdict(), "p1": sample_verdict()}
    bundle = make_bundle()
    bundle = replace(bundle, causal=replace(bundle.causal, names_causes=False))

    assert [f.bundle_id for f in falls(bundle, both)] == ["p1", "p0"]


@pytest.mark.parametrize(
    ("rows", "due"),
    [
        ({}, True),
        (stored(), False),
        (stored(7), True),  # its first seven days: the report shows fourteen now
        (stored(said=SAID.model_copy(update={"version": "older"})), True),
        (stored(window=(PATCH_DAY - timedelta(days=1), PATCH_DAY + timedelta(days=12))), True),
    ],
    ids=["new", "written", "longer", "new method", "moved"],
)
def test_a_section_is_written_once_for_the_same_days_and_method(
    rows: dict[tuple[str, int], StoredSaid], due: bool
) -> None:
    tonight = falls(make_bundle(), {"p1": sample_verdict()})

    assert [f.bundle_id for f in still_due(tonight, rows)] == (["p1"] if due else [])


def test_the_site_shows_a_section_on_the_same_days_only() -> None:
    tonight = falls(make_bundle(), {"p1": sample_verdict()})
    older = SAID.model_copy(update={"version": "older"})
    empty = SAID.model_copy(update={"points": ()})

    assert sections(tonight, stored()) == {"p1": SAID}
    # Until the new method's section is written, the old one stays, as an old report does.
    assert sections(tonight, stored(said=older)) == {"p1": older}
    assert sections(tonight, stored(7)) == {}
    assert sections(tonight, stored(said=empty)) == {}
    assert sections([], stored()) == {}  # no longer a clear fall


def test_the_evidence_keeps_ids_and_never_a_review() -> None:
    found = Found(
        SAID,
        (Counted("It crashes.", "shown", (7, 9), 100, 0.35, 0.04), Counted("", "copied")),
        Sample((1, 2), (20,), (7, 8, 9), (20,), 3, 1),
        {7: {"It crashes.": 0.9}, 8: {"It crashes.": 0.1}, 9: {"It crashes.": 0.8}},
    )

    assert evidence(found) == {
        "read": [1, 2],
        "read_before": [20],
        "counted": [7, 8, 9],
        "counted_before": [20],
        "sentences": [
            {"text": "It crashes.", "outcome": "shown", "share": 0.35, "before": 0.04,
             "reviews": [7, 9]},
            {"text": "", "outcome": "copied", "share": 0.0, "before": None, "reviews": []},
        ],
    }  # fmt: skip


# The reviews, from the search index.


class FakeQdrant:
    """Points by id, given out two at a time; keeps what it was asked."""

    def __init__(self, points: dict[int, dict[str, Any]]) -> None:
        self.points = points
        self.filters: list[models.Filter] = []

    def scroll(self, collection: str, **asked: Any) -> tuple[list[Any], int | None]:
        self.filters.append(asked["scroll_filter"])
        assert asked["with_vectors"] is False
        ids = sorted(self.points)
        start = 0 if asked["offset"] is None else ids.index(asked["offset"])
        page = ids[start : start + 2]
        rest = ids[start + 2 :]
        fields = asked["with_payload"]
        return self._records(page, fields), rest[0] if rest else None

    def retrieve(self, collection: str, ids: list[int], **asked: Any) -> list[Any]:
        assert asked["with_vectors"] is False
        return self._records([i for i in ids if i in self.points], asked["with_payload"])

    def _records(self, ids: list[int], fields: list[str]) -> list[Any]:
        return [SimpleNamespace(id=i, payload={f: self.points[i][f] for f in fields}) for i in ids]


def test_the_index_gives_the_negative_reviews_of_the_days() -> None:
    awards = date(2025, 11, 25)
    client = FakeQdrant(
        {
            1: {"day": 20251120, "text": "one"},
            2: {"day": 20251125, "text": "two"},  # in the Steam Awards week
            3: {"day": 20251210, "text": "three"},
        }
    )
    reviews = IndexReviews(client, "reviews", as_of_run_id=60)
    days = Days(date(2025, 11, 20), date(2025, 12, 10), 0, 0)

    assert awards not in replace(days, awards=False).dates()
    assert reviews.negative(GAME, days) == [1, 2, 3]
    assert reviews.negative(GAME, replace(days, awards=False)) == [1, 3]
    asked = {c.key: c for c in client.filters[0].must}  # type: ignore[union-attr]
    assert asked["appid"].match.value == GAME  # type: ignore[union-attr]
    assert asked["voted_up"].match.value is False  # type: ignore[union-attr]
    window: Any = asked["day"].range  # type: ignore[union-attr]
    assert (window.gte, window.lte) == (20251120, 20251210)
    # As of the night's data: a review that arrives while it runs isn't read.
    assert asked["first_seen_run_id"].range.lte == 60  # type: ignore[union-attr]


def test_the_index_gives_the_texts_it_still_has() -> None:
    client = FakeQdrant({i: {"day": 20251120, "text": f"review {i}"} for i in range(1, 400)})
    reviews = IndexReviews(client, "reviews", as_of_run_id=60)

    texts = reviews.texts([5, 399, 4, 9_999])

    assert texts == {5: "review 5", 399: "review 399", 4: "review 4"}
    assert len(reviews.texts(range(1, 400))) == 399
