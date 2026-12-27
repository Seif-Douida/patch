"""Static checks on the dbt project: history is protected, statistics are pinned (spec §6.4)."""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

import yaml

from patchpulse.labeling.taxonomy import ASPECTS, NEW_ASPECT, TAXONOMY_VERSION
from patchpulse.pipeline.runner import ASPECT_TABLES, REBUILD_ASPECTS

DBT = Path(__file__).resolve().parents[2] / "dbt"
SEASONS = ("Spring", "Summer", "Autumn", "Winter")
# Incremental core models that may be rebuilt: everything they hold is still in `raw`.
REBUILDABLE = {"bridge_review_aspect"}  # from raw.review_aspect_score, which keeps every score


def sale_calendar() -> list[dict[str, str]]:
    with (DBT / "seeds" / "steam_sale_calendar.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def config_block(sql: str) -> str:
    match = re.search(r"\{\{\s*config\((.*?)\)\s*\}\}", sql, flags=re.DOTALL)
    return match.group(1) if match else ""


def test_incremental_core_models_cannot_be_full_refreshed() -> None:
    # raw.steam_review keeps every version, but rebuilding millions of rows would burn the free
    # SQL allowance; `dbt build --full-refresh` must never rebuild core history by accident.
    incremental = [
        path
        for path in (DBT / "models" / "core").glob("*.sql")
        if "materialized='incremental'" in config_block(path.read_text(encoding="utf-8"))
    ]
    assert {path.stem for path in incremental} >= REBUILDABLE
    for path in incremental:
        protected = "full_refresh=false" in config_block(path.read_text(encoding="utf-8"))
        assert protected != (path.stem in REBUILDABLE), path.name


def test_wilson_interval_is_90_percent() -> None:
    macro = (DBT / "macros" / "wilson_bounds.sql").read_text(encoding="utf-8")
    assert "z=1.6449" in macro


def test_schemas_are_used_exactly_as_named() -> None:
    # Without this override dbt would build "dbo_core" instead of "core".
    macro = (DBT / "macros" / "generate_schema_name.sql").read_text(encoding="utf-8")
    assert "custom_schema_name | trim" in macro


def test_profile_reads_every_connection_setting_from_pp_env_vars() -> None:
    profile = (DBT / "profiles.yml").read_text(encoding="utf-8")
    for name in ("PP_DB_HOST", "PP_DB_NAME", "PP_DB_USER", "PP_DB_PASSWORD"):
        assert f"env_var('{name}')" in profile
    assert "backend: mssql-python" in profile


def test_sale_calendar_has_every_season_since_the_earliest_backfill() -> None:
    # A seasonal sale inflates review volume; a missing one would pass for an ordinary week in the
    # history the backfill loads, and be read as a patch effect.
    games = yaml.safe_load((DBT.parent / "config" / "games.yaml").read_text(encoding="utf-8"))
    first_year = min(game["backfill_start"] for game in games["games"]).year
    names = {sale["sale_name"] for sale in sale_calendar()}
    last_year = max(int(name.split()[-1]) for name in names if name.startswith("Winter"))

    expected = {
        f"{season} Sale {year}" for year in range(first_year, last_year + 1) for season in SEASONS
    }

    assert sorted(expected - names) == []


def test_sale_calendar_has_the_late_november_week_of_every_year() -> None:
    # Reviews jump on all of Steam while the Steam Awards take nominations, next to Black Friday
    # offers. The Autumn Sale covered that week until 2024; since 2025 it has its own row.
    sales = sale_calendar()
    last_year = max(
        int(sale["sale_name"].split()[-1]) for sale in sales if "Winter" in sale["sale_name"]
    )
    late_november = {
        year
        for year in range(2023, last_year + 1)
        for sale in sales
        if sale["start_date"] <= f"{year}-11-27" <= sale["end_date"]
    }

    assert sorted(late_november) == list(range(2023, last_year + 1))


def test_sales_are_in_order_and_cite_valve() -> None:
    sales = sale_calendar()
    starts = [date.fromisoformat(sale["start_date"]) for sale in sales]

    assert starts == sorted(starts)
    for sale in sales:
        start, end = date.fromisoformat(sale["start_date"]), date.fromisoformat(sale["end_date"])
        assert 7 <= (end - start).days <= 19, sale["sale_name"]
        assert re.search(
            r"//(partner\.steamgames|store\.steampowered|steamcommunity)\.com/", sale["source_url"]
        ), sale["sale_name"]


def test_aspect_seed_matches_the_taxonomy() -> None:
    # dim_aspect, the bridge's unpivot and the export all follow the Python taxonomy's order.
    with (DBT / "seeds" / "aspects.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["code"] for row in rows] == list(ASPECTS)
    assert {row["taxonomy_version"] for row in rows} == {TAXONOMY_VERSION}
    assert all(row["name"] and row["description"] for row in rows)
    project = yaml.safe_load((DBT / "dbt_project.yml").read_text(encoding="utf-8"))
    assert project["vars"]["aspects"] == list(ASPECTS)


def test_the_aspect_models_read_the_current_taxonomys_scores_only() -> None:
    macro = (DBT / "macros" / "aspect_changes.sql").read_text(encoding="utf-8")
    assert f"{{{{ score }}}}.p_{NEW_ASPECT} is not null" in macro
    for path in (DBT / "models").rglob("*.sql"):
        sql = path.read_text(encoding="utf-8")
        reads = len(re.findall(r"from \{\{ source\('raw', 'review_aspect_score'\) \}\}", sql))
        assert sql.count("in_current_taxonomy(") == reads, path.name


def test_the_nightly_rebuilds_the_tables_that_hold_aspects() -> None:
    variable = "rebuild_aspects"
    assert ("--vars", f"{{{variable}: true}}") == REBUILD_ASPECTS
    project = yaml.safe_load((DBT / "dbt_project.yml").read_text(encoding="utf-8"))
    assert project["vars"][variable] is False
    rebuilt = {
        path.stem
        for path in (DBT / "models").rglob("*.sql")
        if f"full_refresh=(true if var('{variable}') else none)" in path.read_text(encoding="utf-8")
    }
    assert rebuilt == set(ASPECT_TABLES)
