"""The static JSON the dashboard is built from (spec §5: the web tier never queries SQL)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from agent_fixtures import SAMPLE_QUOTE, sample_report, sample_verdict
from sqlalchemy import Connection

from patchpulse.agent.report import Finding, Report
from patchpulse.agent.said import Point, Said
from patchpulse.agent.verdict import Verdict
from patchpulse.causal.config import CAUSAL_CONFIG_PATH, read_causal_config
from patchpulse.export.site import (
    ATTRIBUTION,
    MIN_ASPECT_F1,
    SCHEMA_VERSION,
    AspectDayRow,
    AspectModel,
    Aspects,
    DayRow,
    EffectRow,
    Effects,
    GameRow,
    PatchRow,
    _effects,
    _longest_horizons,
    read_aspect_model,
    shape_site_export,
)
from patchpulse.labeling.taxonomy import ASPECTS

GENERATED = datetime(2026, 9, 29, 3, 30, tzinfo=UTC)
HD2 = GameRow(appid=553850, name="Helldivers 2", genres="Action")
CS2 = GameRow(appid=949230, name="Cities: Skylines II", genres="Simulation")


def day(appid: int, when: date, n: int, positive: int, **extra: Any) -> DayRow:
    share = positive / n if n else None
    return DayRow(
        appid=appid,
        date=when,
        n_reviews=n,
        n_positive=positive,
        pos_share=share,
        pos_lo90=extra.get("lo", share),
        pos_hi90=extra.get("hi", share),
        discount_pct=extra.get("discount"),
        is_sale=extra.get("sale", False),
    )


def patch(
    appid: int, when: date, title: str, patch_type: str = "patch", patch_id: str | None = None
) -> PatchRow:
    return PatchRow(
        appid=appid,
        published_at=datetime(when.year, when.month, when.day, 9, tzinfo=UTC),
        title=title,
        url=f"https://example.com/{appid}",
        patch_type=patch_type,
        is_treatment_candidate=patch_type in {"patch", "major_update"},
        patch_id=patch_id or f"{appid}-{when}-{title}",
    )


F1 = {code: 0.75 for code in ASPECTS}
MODEL = AspectModel(family="s0", version="20261012T223218Z", test_macro_f1=0.61391133, aspect_f1=F1)


def export(
    games: list[GameRow],
    days: list[DayRow],
    patches: list[PatchRow],
    aspects: Aspects | None = None,
    effects: Effects | None = None,
    reports: dict[str, Report] | None = None,
    verdicts: dict[str, Verdict] | None = None,
    said: dict[str, Said] | None = None,
) -> dict[str, bytes]:
    return shape_site_export(
        games,
        days,
        patches,
        data_version=42,
        generated_at=GENERATED,
        aspects=aspects,
        effects=effects,
        reports=reports,
        verdicts=verdicts,
        said=said,
    )


def mentions(**counts: int) -> tuple[int, ...]:
    return tuple(counts.get(code, 0) for code in ASPECTS)


def aspect_day(
    appid: int,
    when: date,
    scored: tuple[int, int],
    neg: tuple[int, ...] = mentions(),
    pos: tuple[int, ...] = mentions(),
    none: tuple[int, int] = (0, 0),
) -> AspectDayRow:
    return AspectDayRow(appid, when, *scored, *none, neg=neg, pos=pos)


def load(files: dict[str, bytes], path: str) -> Any:
    return json.loads(files[path])


D1 = date(2026, 9, 20)


def test_export_is_deterministic() -> None:
    days = [day(553850, D1, 3, 2), day(553850, D1 + timedelta(days=1), 1, 1)]
    patches = [patch(553850, D1, "7.1.1"), patch(553850, D1, "7.1.0")]

    first = export([HD2, CS2], days, patches)
    shuffled = export([CS2, HD2], list(reversed(days)), list(reversed(patches)))

    assert first == shuffled


def test_export_includes_attribution_and_data_version() -> None:
    index = load(export([HD2], [day(553850, D1, 3, 2)], []), "index.json")

    assert index["attribution"] == ATTRIBUTION == "Data from Steam"
    assert index["data_version"] == 42
    assert index["schema_version"] == SCHEMA_VERSION
    assert index["generated_at"] == "2026-09-29T03:30:00Z"


def test_game_file_lists_only_that_games_patches() -> None:
    files = export(
        [HD2, CS2],
        [day(553850, D1, 1, 1), day(949230, D1, 1, 0)],
        [patch(553850, D1, "HD2 patch"), patch(949230, D1, "CS2 patch")],
    )

    assert [p["title"] for p in load(files, "games/553850.json")["patches"]] == ["HD2 patch"]
    assert [p["title"] for p in load(files, "games/949230.json")["patches"]] == ["CS2 patch"]


def test_floats_are_rounded_and_dates_are_iso() -> None:
    files = export([HD2], [day(553850, D1, 3, 2, lo=0.312345678, hi=0.912345678)], [])

    (point,) = load(files, "games/553850.json")["series"]
    assert point == {
        "date": "2026-09-20",
        "n": 3,
        "pos": 2,
        "share": 0.6667,
        "lo": 0.3123,
        "hi": 0.9123,
        "sale": False,
        "discount": None,
    }


def test_series_fills_a_one_day_price_gap() -> None:
    def discounts(*values: int | None) -> list[int | None]:
        days = [
            day(553850, D1 + timedelta(days=i), 2, 1, sale=True, discount=value)
            for i, value in enumerate(values)
        ]
        series = load(export([HD2], days, []), "games/553850.json")["series"]
        return [point["discount"] for point in series]

    # The nightly runs every other night: the day between two equal prices takes theirs.
    assert discounts(30, None, 30) == [30, 30, 30]
    # A discount ended there: the day stays unknown, never "0% off".
    assert discounts(30, None, 0) == [30, None, 0]


def test_latest_summary_covers_the_last_30_days() -> None:
    last = D1 + timedelta(days=40)
    days = [
        day(553850, D1, 100, 0),
        day(553850, last - timedelta(days=5), 3, 3),
        day(553850, last, 1, 0),
    ]

    (game,) = load(export([HD2], days, []), "index.json")["games"]

    assert game["latest"] == {"days": 30, "to": last.isoformat(), "n": 4, "share": 0.75}
    assert game["first_date"] == D1.isoformat()


def test_game_without_data_yet_is_listed_without_a_summary() -> None:
    (game,) = load(export([HD2], [], []), "index.json")["games"]

    assert game["latest"] is None
    assert "games/553850.json" in export([HD2], [], [])


def test_export_leaves_out_comparison_games() -> None:
    # Phase 4: comparison games (role donor) are stored as daily counts only, never shown.
    donor = GameRow(appid=1245620, name="Elden Ring", genres="Action, RPG", role="donor")
    both = GameRow(appid=949230, name="Cities: Skylines II", genres="Simulation", role="both")
    days = [day(1245620, D1, 50, 40), day(553850, D1, 10, 8)]
    patches = [patch(1245620, D1, "Patch 1.16")]

    files = export([HD2, donor, both], days, patches)

    assert "games/1245620.json" not in files
    assert {g["appid"] for g in load(files, "index.json")["games"]} == {553850, 949230}


def test_files_end_with_a_newline_and_are_utf8() -> None:
    files = export([CS2], [], [patch(949230, D1, "Patch 1.6.2f1 — Autumn Breeze")])

    assert all(content.endswith(b"\n") for content in files.values())
    assert "—" in files["games/949230.json"].decode("utf-8")


def test_aspect_counts_have_a_fixed_shape() -> None:
    days = [day(553850, D1, 5, 3), day(553850, D1 + timedelta(days=1), 4, 1)]
    aspect_days = [
        aspect_day(
            553850,
            D1,
            (2, 3),
            neg=mentions(performance=2),
            pos=mentions(content=1),
            none=(0, 2),
        ),
        aspect_day(
            553850, D1 + timedelta(days=1), (3, 1), neg=mentions(performance=1, monetization=2)
        ),
    ]

    first = export([HD2, CS2], days, [], Aspects(MODEL, aspect_days))
    shuffled = export([CS2, HD2], days[::-1], [], Aspects(MODEL, aspect_days[::-1]))

    assert first == shuffled
    game = load(first, "games/553850.json")
    assert game["schema_version"] == SCHEMA_VERSION == 6
    assert game["aspects"]["codes"] == list(ASPECTS)
    assert game["aspects"]["days"][0] == {
        "date": "2026-09-20",
        "scored": [2, 3],
        "neg": list(mentions(performance=2)),
        "pos": list(mentions(content=1)),
        "none": [0, 2],  # they give no reason
    }
    assert [d["date"] for d in game["aspects"]["days"]] == ["2026-09-20", "2026-09-21"]
    index = load(first, "index.json")
    assert index["aspect_model"] == {
        "family": "s0",
        "version": "20261012T223218Z",
        "test_macro_f1": 0.6139,
        "aspect_f1": F1,
    }
    hd2 = next(g for g in index["games"] if g["appid"] == 553850)
    assert hd2["top_complaint_30d"] == {"code": "performance", "share": 0.6, "n": 5}
    cs2 = next(g for g in index["games"] if g["appid"] == 949230)
    assert cs2["top_complaint_30d"] is None
    assert load(first, "games/949230.json")["aspects"] == {"codes": list(ASPECTS), "days": []}


def test_top_complaint_covers_the_last_30_days_and_skips_enjoyment() -> None:
    # "Boring" doesn't say what to complain about.
    last = D1 + timedelta(days=40)
    days = [day(553850, D1, 10, 0), day(553850, last, 10, 0)]
    aspect_days = [
        aspect_day(553850, D1, (10, 0), neg=mentions(monetization=10)),
        aspect_day(553850, last, (10, 0), neg=mentions(enjoyment=6, stability_bugs=3)),
    ]

    (game,) = load(export([HD2], days, [], Aspects(MODEL, aspect_days)), "index.json")["games"]

    assert game["top_complaint_30d"] == {"code": "stability_bugs", "share": 0.3, "n": 10}


def test_without_a_model_the_aspect_fields_are_null() -> None:
    files = export([HD2], [day(553850, D1, 3, 2)], [])

    index = load(files, "index.json")
    assert index["schema_version"] == SCHEMA_VERSION
    assert index["aspect_model"] is None
    assert index["games"][0]["top_complaint_30d"] is None
    assert load(files, "games/553850.json")["aspects"] is None


def test_aspect_model_is_read_from_model_json(tmp_path: Path) -> None:
    (tmp_path / "model.json").write_text(
        json.dumps({"family": "s0", "version": "v1", "metrics": {"test_macro_f1": 0.6}}),
        encoding="utf-8",
    )

    assert read_aspect_model(tmp_path) == AspectModel("s0", "v1", 0.6)
    (tmp_path / "model.json").write_text(
        json.dumps(
            {
                "family": "s0",
                "version": "v1",
                "metrics": {"test_macro_f1": 0.6, "test_f1_performance": 0.87, "other": 1.0},
            }
        ),
        encoding="utf-8",
    )
    assert read_aspect_model(tmp_path) == AspectModel("s0", "v1", 0.6, {"performance": 0.87})
    assert read_aspect_model(None) is None
    # An unreadable model.json loses the model block for a night; it never fails the export.
    assert read_aspect_model(tmp_path / "missing") is None


def test_weak_aspects_are_named_and_left_out_of_the_top_complaint() -> None:
    # An aspect the model detects with F1 under MIN_ASPECT_F1 on gold test isn't a headline.
    model = AspectModel("s0", "v1", 0.61, {"ux_controls": 0.48, "performance": 0.87})
    days = [day(553850, D1, 10, 0)]
    aspect_days = [aspect_day(553850, D1, (10, 0), neg=mentions(ux_controls=6, performance=3))]

    files = export([HD2], days, [], Aspects(model, aspect_days))

    index = load(files, "index.json")
    assert index["aspect_model"]["aspect_f1"] == {"performance": 0.87, "ux_controls": 0.48}
    assert MIN_ASPECT_F1 == 0.5
    assert index["games"][0]["top_complaint_30d"] == {"code": "performance", "share": 0.3, "n": 10}


def test_an_aspect_without_a_recorded_score_is_never_the_top_complaint() -> None:
    # On 21 Dec 2026 the champion's model.json held no scores: a missing one read as perfect, and
    # an aspect at F1 0.18 headlined Helldivers 2. Unknown isn't reliable.
    days = [day(553850, D1, 10, 0)]
    aspect_days = [aspect_day(553850, D1, (10, 0), neg=mentions(access_drm=6, performance=3))]

    partly = AspectModel("s0", "v1", 0.61, {"performance": 0.87})
    index = load(export([HD2], days, [], Aspects(partly, aspect_days)), "index.json")
    assert index["games"][0]["top_complaint_30d"] == {"code": "performance", "share": 0.3, "n": 10}

    unscored = AspectModel("s0", "v1", None)
    index = load(export([HD2], days, [], Aspects(unscored, aspect_days)), "index.json")
    assert index["games"][0]["top_complaint_30d"] is None


def test_a_model_without_scores_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    record = {"family": "s0", "version": "v9", "metrics": {}}
    (tmp_path / "model.json").write_text(json.dumps(record), encoding="utf-8")

    assert read_aspect_model(tmp_path) == AspectModel("s0", "v9", None)
    assert "no gold-test scores" in caplog.text


TOO_FEW = "too few comparison games without their own patch (3 of 5 needed)"
NO_TRACK = "the comparison games didn't track the game before the patch"


def effect_row(bundle_id: str, horizon: int, method: str, **values: Any) -> EffectRow:
    return EffectRow(
        bundle_id=bundle_id,
        horizon=horizon,
        effect=values.get("effect"),
        lo90=values.get("lo90"),
        hi90=values.get("hi90"),
        method=method,
        flags=frozenset(values.get("flags", ())),
        reason=values.get("reason"),
    )


def effects(
    *rows: EffectRow, method: str = "synth", report: str | None = None, validated: bool = True
) -> Effects:
    return Effects(
        default_method=method,
        effects_version="e2",
        benchmark_report=report,
        validated=validated,
        rows=list(rows),
    )


def horizon(days: int, ends: str, **values: Any) -> dict[str, Any]:
    return {
        "days": days,
        "ends": ends,
        "effect": values.get("effect"),
        "lo90": values.get("lo90"),
        "hi90": values.get("hi90"),
        "method": values.get("method"),
        "flags": values.get("flags", []),
        "reason": values.get("reason"),
    }


def test_patch_effects_in_schema_3() -> None:
    # The night of 29 Sep: the last complete day is 28 Sep.
    patches = [
        patch(553850, date(2026, 8, 1), "Patch 1.0", patch_id="a"),
        patch(553850, date(2026, 8, 3), "Patch 1.0.1", patch_id="b"),  # joins a's bundle
        patch(553850, date(2026, 8, 3), "Hotfix", "hotfix", patch_id="h"),  # not a candidate
        patch(553850, date(2026, 8, 20), "Patch 1.1", patch_id="c"),  # d starts 10 days later
        patch(553850, date(2026, 8, 30), "Patch 1.2", patch_id="d"),  # nothing stored yet
        patch(553850, date(2026, 9, 25), "Patch 1.3", patch_id="e"),  # 7 days end 1 Oct
    ]
    served = effects(
        effect_row(
            "a",
            7,
            "synth",
            effect=-4.123456,
            lo90=-6.0,
            hi90=-2.2,
            flags={"volume_spike", "confounded"},
        ),
        # Synthetic control had none: interrupted time series, with synthetic control's reason.
        effect_row("a", 14, "its", effect=-3.5, lo90=-5.0, hi90=-2.0, reason=TOO_FEW),
        effect_row("c", 7, "synth", reason=NO_TRACK),
    )

    game = load(export([HD2], [], patches, effects=served), "games/553850.json")

    blocks = {p["title"]: p["effect"] for p in game["patches"]}
    estimated = {
        "start": "2026-08-01",
        "horizons": [
            horizon(
                7,
                "2026-08-07",
                effect=-4.1235,
                lo90=-6.0,
                hi90=-2.2,
                method="synth",
                flags=["confounded", "volume_spike"],
            ),
            horizon(
                14, "2026-08-14", effect=-3.5, lo90=-5.0, hi90=-2.0, method="its", reason=TOO_FEW
            ),
        ],
    }
    assert blocks["Patch 1.0"] == estimated
    assert blocks["Patch 1.0.1"] == estimated  # one bundle, one estimate
    assert blocks["Hotfix"] is None
    assert blocks["Patch 1.1"] == {
        "start": "2026-08-20",
        "horizons": [
            horizon(7, "2026-08-26", method="synth", reason=NO_TRACK),
            horizon(14, "2026-09-02", reason="another_patch_within_14_days"),
        ],
    }
    assert blocks["Patch 1.2"] == {
        "start": "2026-08-30",
        "horizons": [
            horizon(7, "2026-09-05", reason="not_estimated_yet"),
            horizon(14, "2026-09-12", reason="not_estimated_yet"),
        ],
    }
    assert blocks["Patch 1.3"] == {
        "start": "2026-09-25",
        "horizons": [
            horizon(7, "2026-10-01", reason="window_not_complete"),
            horizon(14, "2026-10-08", reason="window_not_complete"),
        ],
    }


def test_no_estimate_is_read_while_no_report_names_a_cause() -> None:
    """The night doesn't refresh them, so the site must not show old ones."""
    nothing = cast(Connection, None)  # reading the database would fail

    assert read_causal_config(CAUSAL_CONFIG_PATH).names_causes is False
    assert _effects(nothing, CAUSAL_CONFIG_PATH) is None


def test_index_names_the_default_method() -> None:
    report = "reports/causal/benchmark.md"
    patches = [patch(553850, D1, "Patch 1.0")]

    with_effects = export([HD2], [], patches, effects=effects(method="synth", report=report))
    unvalidated = export(
        [HD2], [], patches, effects=effects(method="its", report=report, validated=False)
    )
    without = export([HD2], [], patches)

    assert load(with_effects, "index.json")["causal"] == {
        "default_method": "synth",
        "effects_version": "e2",
        "benchmark_report": report,
        "validated": True,
    }
    assert load(unvalidated, "index.json")["causal"]["validated"] is False  # ADR-007 rule 3
    # Without the effects input (no stored estimates read), no causal block and no estimates.
    assert load(without, "index.json")["causal"] is None
    assert [p["effect"] for p in load(without, "games/553850.json")["patches"]] == [None]


# Schema 4 (Phase 5, design D6 and D11): each patch bundle's report, as its public copy.
BUNDLE_PATCHES = [
    patch(553850, date(2026, 8, 1), "Patch 1.0", patch_id="a"),
    patch(553850, date(2026, 8, 3), "Patch 1.0.1", patch_id="b"),  # joins a's bundle
    patch(553850, date(2026, 8, 3), "Hotfix", "hotfix", patch_id="h"),  # not a candidate
    patch(553850, date(2026, 8, 20), "Patch 1.1", patch_id="c"),  # its own bundle, no report yet
]


def test_a_group_with_another_update_close_behind_has_no_long_report() -> None:
    close = patch(553850, date(2026, 8, 10), "Patch 1.0.2", patch_id="d")

    assert _longest_horizons(BUNDLE_PATCHES) == {"a": 14, "c": 14}
    assert _longest_horizons([*BUNDLE_PATCHES, close]) == {"a": 7, "d": 7, "c": 14}


def test_reports_are_exported_as_public_copies() -> None:
    files = export([HD2], [], BUNDLE_PATCHES, reports={"a": sample_report("a", 14)})

    content = files["reports/a.json"]
    document = json.loads(content)
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["data_version"] == 42
    assert document["attribution"] == ATTRIBUTION
    report = document["report"]
    assert (report["bundle_id"], report["horizon"]) == ("a", 14)
    (claim,) = report["claims"]
    assert (claim["based_on"], claim["supported_by"]) == (2310, None)  # cites a result
    assert report["withheld"] == {"V4": 1}
    # The stored copy's quote spans, review ids and withheld text never reach the site.
    text = content.decode("utf-8")
    assert SAMPLE_QUOTE not in text
    for review_id in ("7001", "7002", "7003"):
        assert review_id not in text
    assert "The patch caused the drop." not in text
    assert "quote_spans" not in text
    assert "review_ids" not in text


def test_patch_links_its_bundle_report() -> None:
    reports = {"a": sample_report("a", 7), "gone": sample_report("gone", 7)}

    files = export([HD2], [], BUNDLE_PATCHES, reports=reports)

    links = {p["title"]: p["report"] for p in load(files, "games/553850.json")["patches"]}
    assert links == {"Patch 1.0": "a", "Patch 1.0.1": "a", "Hotfix": None, "Patch 1.1": None}
    # A report no patch links to (its bundle has changed since) isn't exported.
    assert sorted(name for name in files if name.startswith("reports/")) == ["reports/a.json"]
    assert load(files, "index.json")["reports"] == 1
    without = export([HD2], [], BUNDLE_PATCHES)
    assert load(without, "index.json")["reports"] == 0
    assert [p["report"] for p in load(without, "games/553850.json")["patches"]] == [None] * 4


# Schema 6: tonight's verdict on each update, beside the report that was stored.
def test_patches_and_reports_carry_tonights_verdict() -> None:
    tonight = {
        "a": sample_verdict(),
        "c": sample_verdict("none", "No clear change"),  # no report yet
        "gone": sample_verdict(),
    }

    files = export(
        [HD2], [], BUNDLE_PATCHES, reports={"a": sample_report("a", 14)}, verdicts=tonight
    )

    patches = load(files, "games/553850.json")["patches"]
    # The site shows the posts of one bundle as one update.
    assert {p["title"]: p["bundle"] for p in patches} == {
        "Patch 1.0": "a",
        "Patch 1.0.1": "a",
        "Hotfix": None,
        "Patch 1.1": "c",
    }
    shown = {p["title"]: p["verdict"] for p in patches}
    assert shown["Patch 1.0"] == {
        "level": "clear",
        "title": "Positive reviews fell from 85% to 65%",
        "lede": "Positive reviews fell from 85% to 65% in the 7 days from the update.",
        "before": 85,
        "after": 65,
    }
    assert shown["Patch 1.0.1"] == shown["Patch 1.0"]  # one bundle, one verdict
    assert shown["Hotfix"] is None
    assert shown["Patch 1.1"]["level"] == "none"
    # The report's page gets all of it, beside the report and not inside it.
    document = load(files, "reports/a.json")
    assert document["verdict"] == tonight["a"].model_dump(mode="json")
    assert "verdict" not in document["report"]


def test_a_report_carries_what_players_say_when_there_is_a_section() -> None:
    said = Said(
        version="1a2b3c",
        points=(Point(text="The game crashes when a mission starts.", share=35, before=None),),
        counted=500,
        total=4_772,
        counted_before=36,
        total_before=36,
        withheld=("rare",),
    )
    stored = {"a": sample_report("a", 14), "c": sample_report("c", 7)}

    files = export([HD2], [], BUNDLE_PATCHES, reports=stored, said={"a": said, "gone": said})

    assert load(files, "reports/a.json")["said"] == {
        "version": "1a2b3c",
        "points": [
            {"text": "The game crashes when a mission starts.", "share": 35, "before": None}
        ],
        "counted": 500,
        "total": 4772,
        "counted_before": 36,
        "total_before": 36,
        "grew": True,
        "withheld": ["rare"],
    }
    assert load(files, "reports/c.json")["said"] is None


def test_without_tonights_verdict_a_report_keeps_its_own() -> None:
    older = sample_verdict("back", "Back to its usual level")
    report = sample_report("a", 14).model_copy(update={"verdict": older})

    kept = export([HD2], [], BUNDLE_PATCHES, reports={"a": report})
    changed = export(
        [HD2], [], BUNDLE_PATCHES, reports={"a": report}, verdicts={"a": sample_verdict()}
    )
    neither = export([HD2], [], BUNDLE_PATCHES, reports={"a": sample_report("a", 14)})

    def levels(files: dict[str, bytes]) -> tuple[str | None, str | None]:
        on_page = load(files, "reports/a.json")["verdict"]
        on_game = load(files, "games/553850.json")["patches"][0]["verdict"]
        return (on_page and on_page["level"], on_game and on_game["level"])

    assert levels(kept) == ("back", "back")
    assert levels(changed) == ("clear", "clear")
    assert levels(neither) == (None, None)


def test_an_older_report_never_says_what_the_update_did() -> None:
    # Reports are rewritten a few a night, so most pages carry an older one for a while.
    report = sample_report("a", 14)
    caused = report.claims[0].model_copy(
        update={"claim_id": "c2", "claim_type": "causal", "text": "Patch 1.0 cost 12 points."}
    )
    credited = Finding(title="The patch", hypothesis="H1", claim_ids=["c2"])
    older = report.model_copy(
        update={
            "claims": [*report.claims, caused],
            "findings": [*report.findings, credited],
        }
    )

    files = export([HD2], [], BUNDLE_PATCHES, reports={"a": older})

    public = load(files, "reports/a.json")["report"]
    assert [c["claim_id"] for c in public["claims"]] == ["c1"]
    assert [i for f in public["findings"] for i in f["claim_ids"]] == ["c1"]
    # Nor an effect stated with a doubt: the estimates behind them are no longer refreshed.
    hedged = older.model_copy(
        update={"claims": [report.claims[0], caused.model_copy(update={"reworded": True})]}
    )
    kept = export(
        [HD2], [], BUNDLE_PATCHES, reports={"a": hedged}, verdicts={"a": sample_verdict()}
    )
    assert len(load(kept, "reports/a.json")["report"]["claims"]) == 1
