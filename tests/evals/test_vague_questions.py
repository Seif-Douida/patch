"""The script that measures Ask's rule for vague questions, and the report it left."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from patchpulse.agent.verdict import VERDICT_VERSION
from patchpulse.causal.config import read_causal_config
from patchpulse.evals.verdict_dates import Replay, read_dates

ROOT = Path(__file__).parents[2]
CITIES = 949230


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "vague_questions", ROOT / "scripts" / "vague_questions.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_a_month_is_asked_about_in_three_ways(script: ModuleType) -> None:
    asked = list(script.questions(1, date(2026, 1, 20), date(2026, 3, 30)))

    assert [(q.first, q.last) for q in asked] == [
        (date(2026, 2, 1), date(2026, 2, 28)),
        (date(2026, 2, 1), date(2026, 2, 14)),
        (date(2026, 2, 17), date(2026, 2, 28)),
        (date(2026, 3, 1), date(2026, 3, 14)),  # March isn't over
    ]


def test_pretend_updates_are_a_week_apart(script: ModuleType) -> None:
    days = [date(2026, 2, 1) + timedelta(days=k) for k in range(28)]
    drawn = script.draw(days, 9, np.random.default_rng(1))

    assert 2 <= len(drawn) <= 4  # as many as fit, not the nine wanted
    assert all((b - a).days >= 7 for a, b in pairwise(drawn))


def test_a_pretend_update_gets_a_page_of_its_own(script: ModuleType) -> None:
    replay = Replay(read_dates(), read_causal_config())
    plain = replay.game(CITIES)
    first = plain.games[0].days[0].date
    question = next(
        q
        for q in script.questions(CITIES, first, date(2026, 11, 30))
        if q.kind == "the whole month" and not script.updates_in(q, plain)
    )

    pretend = replay.game(CITIES, [question.first + timedelta(days=9)])

    assert script.updates_in(question, pretend) == 1


def test_games_weigh_the_same_on_both_sides(script: ModuleType) -> None:
    def found(appid: int, moved: list[bool], *, pretend: bool) -> list[object]:
        question = script.Question(appid, "the whole month", date(2026, 2, 1), date(2026, 2, 28))
        return [script.Found(question, pretend, m) for m in moved]

    real = found(1, [True, False, False], pretend=False) + found(2, [True], pretend=False)
    chance = found(1, [True, False], pretend=True) + found(2, [False] * 98, pretend=True)

    assert script.share(chance) == pytest.approx(0.01)
    assert script.same_games(real, chance) == pytest.approx((0.5, 0.375))  # 3 parts of 50%, 1 of 0


def test_the_report_is_of_today_s_rules(script: ModuleType) -> None:
    """When this fails, the verdict's rules changed: run scripts/vague_questions.py again."""
    text = (ROOT / script.REPORT).read_text(encoding="utf-8")

    assert f"the verdict rules {VERDICT_VERSION} and seed {script.SEED}" in text
    assert "FAIL" not in text
