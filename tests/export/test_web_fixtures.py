"""The dashboard's sample data is exactly what the exporter produces (the site's data contract)."""

from __future__ import annotations

import json
from pathlib import Path

from site_sample import sample_files

from patchpulse.labeling.taxonomy import ASPECTS

FIXTURES = Path(__file__).resolve().parents[2] / "web" / "fixtures"


def test_web_fixtures_match_the_exporter() -> None:
    # If this fails after an exporter change, regenerate:
    #   uv run python tests/support/site_sample.py web/fixtures
    expected = sample_files()
    committed = {
        path.relative_to(FIXTURES).as_posix(): path.read_bytes()
        for path in FIXTURES.rglob("*.json")
    }

    assert committed == expected
    # The sample carries aspect counts and the model that made them.
    index = json.loads(expected["index.json"])
    assert index["schema_version"] == 6
    assert index["aspect_model"] is not None
    assert set(index["aspect_model"]["aspect_f1"]) == set(ASPECTS)
    for game in index["games"]:
        assert game["top_complaint_30d"] is not None
        aspects = json.loads(expected[f"games/{game['appid']}.json"])["aspects"]
        assert aspects["codes"] == list(ASPECTS)
        assert aspects["days"]
        assert any(sum(day["none"]) for day in aspects["days"])


def test_sample_data_is_invented_not_steam_data() -> None:
    # The fixtures are committed to the public repo; they must never carry real reviews or titles.
    for name, content in sample_files().items():
        # monitoring.json holds numbers and rule names only (no game, no review).
        assert b"(sample data)" in content or name.startswith("games/") or name == "monitoring.json"
        assert b"steamcommunity" not in content
        assert b"store.steampowered" not in content


def test_sample_shows_each_kind_of_estimate() -> None:
    # Schema 3: the site's patch line has a case for each of these (Phase 4 Task 15).
    files = sample_files()
    assert json.loads(files["index.json"])["causal"]["default_method"] == "synth"
    horizons = [
        h
        for name, content in files.items()
        if name.startswith("games/")
        for p in json.loads(content)["patches"]
        if p["effect"] is not None
        for h in p["effect"]["horizons"]
    ]
    assert any(h["effect"] is not None and not h["flags"] for h in horizons)
    assert any(h["effect"] is not None and "confounded" in h["flags"] for h in horizons)
    assert any(
        h["effect"] is None and (h["reason"] or "").startswith("too few comparison games")
        for h in horizons
    )
    assert any(h["reason"] == "window_not_complete" for h in horizons)


def test_sample_shows_each_kind_of_report() -> None:
    # Schema 4: the report page has a case for each of these (Phase 5, design D11).
    files = sample_files()
    reports = {
        name: json.loads(content)["report"]
        for name, content in files.items()
        if name.startswith("reports/")
    }
    assert json.loads(files["index.json"])["reports"] == len(reports) == 3
    verified = [
        r
        for r in reports.values()
        if not r["basic"] and any(c["claim_type"] == "causal" and not c["reworded"]
                                  for c in r["claims"])
    ]  # fmt: skip
    assert verified
    assert any(any(c["reworded"] for c in r["claims"]) and r["withheld"] for r in reports.values())
    assert any(r["basic"] and r["model_ids"] == {} for r in reports.values())
    linked = {
        p["report"]
        for name, content in files.items()
        if name.startswith("games/")
        for p in json.loads(content)["patches"]
        if p["report"]
    }
    assert {f"reports/{bundle}.json" for bundle in linked} == set(reports)
    # Schema 6: every report's page has a verdict, also a report written before there were any.
    documents = {name: json.loads(files[name]) for name in reports}
    assert {d["verdict"]["level"] for d in documents.values()} == {"established", "none"}
    assert any("verdict" not in d["report"] for d in documents.values())
    # Invented quote spans and review ids stay out, as the real ones do.
    for content in (files[name] for name in reports):
        assert b"progression grind" not in content
        assert b"910006" not in content


def test_sample_shows_each_part_of_the_monitoring_page() -> None:
    # Phase 7 (design D10): the Monitoring page has a case for each of these.
    files = sample_files()
    monitoring = json.loads(files["monitoring.json"])
    assert monitoring["schema_version"] == 1
    assert len(monitoring["pipeline"]) == 30
    assert {r["status"] for r in monitoring["pipeline"]} == {"succeeded", "failed"}
    drift = {s["rule"]: s for s in monitoring["drift"]}
    assert all(s["threshold"] is not None and s["points"] for s in drift.values())
    language = drift["drift_language"]
    assert any(p["value"] > language["threshold"] for p in language["points"] if not p["drill"])
    assert any(p["drill"] for p in language["points"])
    assert monitoring["agreement"]["weeks"]
    assert monitoring["agreement"]["reference"] is not None
    # ADR-025: Gemma's weeks and nights before the switch, Decision 1's after it.
    assert monitoring["agreement"]["reference_labeller"] == "gemini-decision-1"
    labellers = [w["labeller"] for w in monitoring["agreement"]["weeks"]]
    assert labellers[0] == "gemma-4-31b"
    assert labellers[-2:] == ["gemini-decision-1", "gemini-decision-1"]
    nights = monitoring["online"]["nights"]
    assert nights
    assert all(n["judge"]["uncalibrated"] for n in nights)
    assert {n["judge"]["model"] for n in nights} == {"gemma-4-31b", "gemini-decision-1"}
    assert monitoring["retrain"]["last_decision"] is not None
    alerts = json.loads(files["alerts.json"])
    assert {a["label"] for a in alerts} == {"alert", "drift"}
    assert set(alerts[0]) == {"number", "title", "opened_at", "label"}
