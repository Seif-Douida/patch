"""The golden incident set (Phase 6 plan Task 3, spec §11.4): every file loads into a strict model,
and a typo, a backwards window, a mismatched id or an untracked game is refused by file name."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pytest

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.evidence import BASELINE_DAYS
from patchpulse.agent.tools import Tools, Trace
from patchpulse.causal.awards import first_day_before
from patchpulse.causal.config import read_causal_config
from patchpulse.causal.placebos import MIN_PLACEBOS
from patchpulse.evals.incidents import INCIDENTS_DIR, load_incidents
from patchpulse.evals.verdict_dates import read_dates

SAMPLE = "manor-lords-2025-10-control"


def copy_sample(tmp_path: Path, old: str = "", new: str = "", *, name: str = SAMPLE) -> Path:
    text = (INCIDENTS_DIR / f"{SAMPLE}.yaml").read_text(encoding="utf-8")
    if old:
        assert old in text
        text = text.replace(old, new, 1)
    (tmp_path / f"{name}.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_the_golden_set_loads() -> None:
    incidents = load_incidents()

    assert len(incidents) == 38
    assert Counter(i.primary_cause for i in incidents) == {
        "no_change": 15,
        "patch": 11,
        "launch_performance": 5,
        "pricing_sale": 4,
        "off_topic": 2,
        "platform_policy": 1,
    }
    assert [i.id for i in incidents] == sorted(i.id for i in incidents)
    assert all(i.window.start <= i.window.end for i in incidents)


def test_a_case_says_when_its_game_is_too_new_for_a_verdict() -> None:
    """A verdict compares with the game's own past weeks and needs MIN_PLACEBOS of them. A case with
    fewer can only get "Not enough data to tell", so it tests nothing and has to say so. Counted
    from the verdict check's daily counts; a launch has no days before it at all."""
    games = {game.appid: game for game in read_dates().games}
    config = read_causal_config()
    wrong = {}
    for case in load_incidents():
        if case.primary_cause == "launch_performance":
            continue
        start, end = case.window.start, case.window.end
        bundle = Bundle(0, date(2027, 1, 1), config, (games[case.appid],))
        before = (first_day_before(start, BASELINE_DAYS), start - timedelta(days=1))
        found = Tools(bundle, Trace()).decompose_change(case.appid, (start, end), before)
        weeks = found["compared_with"]["weeks"]
        if (weeks >= MIN_PLACEBOS) is not case.enough_history:
            wrong[case.id] = weeks

    assert wrong == {}


def test_a_typo_in_an_incident_is_refused(tmp_path: Path) -> None:
    copy_sample(tmp_path, "secondary_causes: []", "secondary_causes: []\nsecondery_causes: []")

    with pytest.raises(ValueError, match=SAMPLE):
        load_incidents(tmp_path)


def test_a_window_that_ends_before_it_starts_is_refused(tmp_path: Path) -> None:
    copy_sample(tmp_path, "end: 2025-11-05", "end: 2025-10-01")

    with pytest.raises(ValueError, match="ends before it starts"):
        load_incidents(tmp_path)


def test_an_id_that_differs_from_its_file_name_is_refused(tmp_path: Path) -> None:
    copy_sample(tmp_path, name="manor-lords-renamed")

    with pytest.raises(ValueError, match="manor-lords-renamed"):
        load_incidents(tmp_path)


def test_an_untracked_game_is_refused(tmp_path: Path) -> None:
    copy_sample(tmp_path, "appid: 1363080", "appid: 4")

    with pytest.raises(ValueError, match="not a tracked game"):
        load_incidents(tmp_path)
