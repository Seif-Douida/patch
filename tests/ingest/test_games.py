"""config/games.yaml is the source of truth for which games are tracked (spec §6.2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from patchpulse.ingest.games import GAMES_FILE, Game, GamesConfigError, Role, load_games

REPO_ROOT = Path(__file__).resolve().parents[2]

GAME = """
  - appid: {appid}
    name: Game {appid}
    genres: [RPG]
    role: {role}
    backfill_start: {start}
"""


def write(tmp_path: Path, *games: str) -> Path:
    path = tmp_path / "games.yaml"
    path.write_text("games:\n" + "".join(games), encoding="utf-8")
    return path


def game(appid: int = 1, role: str = "tracked", start: str = "2024-10-01") -> str:
    return GAME.format(appid=appid, role=role, start=start)


def test_games_yaml_is_valid_and_has_fifteen_tracked_games() -> None:
    games = load_games(REPO_ROOT / GAMES_FILE)

    assert len([g for g in games if g.tracked]) == 15
    appids = {g.appid for g in games}
    assert {553850, 949230, 1091500, 292030, 3751260} <= appids  # incident seeds + Seif's picks
    assert all(g.genres for g in games)


def test_games_released_after_the_default_start_backfill_from_launch() -> None:
    by_appid = {g.appid: g for g in load_games(REPO_ROOT / GAMES_FILE)}

    assert by_appid[949230].backfill_start == date(2023, 10, 24)  # Cities: Skylines II launch
    assert by_appid[3751260].backfill_start == date(2026, 9, 2)  # The Blood of Dawnwalker launch


def test_a_game_is_loaded_with_its_fields(tmp_path: Path) -> None:
    (loaded,) = load_games(write(tmp_path, game(7, role="both")), today=date(2026, 9, 28))

    assert loaded.appid == 7
    assert loaded.role is Role.BOTH
    assert loaded.backfill_start == date(2024, 10, 1)
    assert loaded.release_date is None


def test_games_file_has_donors_and_both() -> None:
    # Phase 4: the first 12 tracked games are comparison games too (role both); 30 comparison-only
    # games (role donor) approved by Seif on 2026-10-21, all with history from 2024-10-01. The three
    # added on 2026-12-22 are shown only (role tracked): they are patched too often to compare with.
    from patchpulse.causal.rules import GenreGroup, genre_group

    games = load_games(REPO_ROOT / GAMES_FILE)
    donors = [g for g in games if g.donor]

    assert len([g for g in games if g.role is Role.BOTH]) == 12
    assert {g.appid for g in games if g.role is Role.TRACKED} == {2807960, 2694490, 2622380}
    assert len(donors) == 30
    assert all(g.backfill_start == date(2024, 10, 1) for g in donors)
    assert all(g.release_date and g.release_date < date(2024, 9, 3) for g in donors)
    groups = [genre_group(g.genres) for g in donors]
    assert (groups.count(GenreGroup.ACTION_RPG), groups.count(GenreGroup.SIM_STRATEGY)) == (22, 8)


def test_role_helpers() -> None:
    def game(role: Role) -> Game:
        return Game(
            appid=1, name="A game", genres=["Action"], role=role, backfill_start=date(2024, 10, 1)
        )

    assert [(game(r).tracked, game(r).donor) for r in (Role.TRACKED, Role.BOTH, Role.DONOR)] == [
        (True, False),
        (True, False),
        (False, True),
    ]


def test_duplicate_appids_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(GamesConfigError, match="duplicate appid 7"):
        load_games(write(tmp_path, game(7), game(7)), today=date(2026, 9, 28))


def test_unknown_role_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GamesConfigError, match="role"):
        load_games(write(tmp_path, game(7, role="spectator")), today=date(2026, 9, 28))


def test_future_backfill_start_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GamesConfigError, match="backfill_start"):
        load_games(write(tmp_path, game(7, start="2027-01-01")), today=date(2026, 9, 28))
