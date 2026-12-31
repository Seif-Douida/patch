"""The script behind the "How we know" page's picture, and the numbers it left for the site."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from patchpulse.agent.bundle import DayRow
from patchpulse.agent.verdict import VERDICT_VERSION
from patchpulse.evals.verdict_dates import read_dates
from patchpulse.evals.verdict_marks import read_marks

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "hidden_drops", ROOT / "scripts" / "hidden_drops.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_a_hidden_drop_takes_the_points_off_its_two_weeks_only(script: ModuleType) -> None:
    game = max(read_dates().games, key=lambda g: len(g.days))
    first = game.days[len(game.days) // 2].date
    hidden = script.hide(game, first, 20, np.random.default_rng(1))

    in_it = {first + timedelta(days=k) for k in range(script.DAYS)}
    before = {d.date: d for d in game.days}
    positives: Counter[date] = Counter()
    for bucket in hidden.buckets:
        positives[bucket.date] += bucket.positives
    for day in hidden.days:
        assert day.totals == before[day.date].totals
        assert positives[day.date] == day.positives  # the two counts still agree
        if day.date not in in_it:
            assert day == before[day.date]

    def share(days: Sequence[DayRow]) -> float:
        kept = [d for d in days if d.date in in_it]
        return 100 * sum(d.positives for d in kept) / sum(d.totals for d in kept)

    assert share(game.days) - share(hidden.days) == pytest.approx(20, abs=2)


def test_the_site_s_numbers_are_those_of_today_s_rules(script: ModuleType) -> None:
    """When this fails, the rules or the dates changed: run scripts/hidden_drops.py again."""
    numbers = json.loads((ROOT / script.SITE).read_text(encoding="utf-8"))
    dates = read_dates()
    groups = Counter(case.group for case in dates.cases)
    marks = read_marks()
    assert marks is not None

    assert numbers["verdict_version"] == VERDICT_VERSION
    assert numbers["dates"] == len(dates.cases)
    assert numbers["ordinary_days"]["checked"] == groups["quiet"]
    assert numbers["ordinary_days"]["clear"] <= marks.clear["quiet"]
    assert numbers["updates"]["checked"] == groups["update"]
    assert numbers["updates"]["clear"] + numbers["updates"]["back"] >= marks.clear_updates
    assert [drop["points"] for drop in numbers["drops"]] == list(script.SIZES)


def test_the_report_and_the_site_say_the_same(script: ModuleType) -> None:
    numbers = json.loads((ROOT / script.SITE).read_text(encoding="utf-8"))
    report = (ROOT / script.REPORT).read_text(encoding="utf-8")
    for drop in numbers["drops"]:
        share = f"{100 * drop['clear'] / drop['checked']:.0f}%"
        assert f"| {drop['points']} points | {drop['checked']:,} | {share} |" in report
