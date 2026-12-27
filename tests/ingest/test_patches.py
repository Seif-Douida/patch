"""Rules-first patch classifier (spec §6.1; plan Decision 2: the LLM fallback waits for Phase 2).

The titles are real Steam news items collected on 2026-09-28, and for rules-v2 on 2026-11-08
(every official post of the tracked games since their data start, and the comparison games'
since 1 Oct 2024); for rules-v3 on 2026-12-22 (every official post of the three games added
then). A synthetic title says so.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from patchpulse.ingest.models import NewsItem
from patchpulse.ingest.patches import CLASSIFIER_VERSION, PatchType, classify, launches_content

OFFICIAL = "steam_community_announcements"
NO_MANS_SKY, HELLDIVERS_2, DEEP_ROCK_GALACTIC = 275850, 553850, 548430
BATTLEFIELD_6, PATH_OF_EXILE_2, NIGHTREIGN = 2807960, 2694490, 2622380


def news(
    title: str,
    tags: list[str] | None = None,
    feedname: str = OFFICIAL,
    appid: int = 1,
    *,
    contents: str = "",
    posted: datetime = datetime(2026, 9, 28, tzinfo=UTC),
) -> NewsItem:
    return NewsItem(
        gid="1",
        appid=appid,
        title=title,
        url="https://example.com",
        contents=contents,
        published_at=posted,
        feedname=feedname,
        feedlabel="Community Announcements",
        tags=tags or [],
    )


@pytest.mark.parametrize(
    ("title", "tags", "expected"),
    [
        ("Devoid of Liberty: 7.1.1", ["patchnotes"], PatchType.PATCH),
        ("Devoid of Liberty: 7.1.0", [], PatchType.PATCH),
        ("Patch 1.6.2f1 - Autumn Breeze", [], PatchType.PATCH),
        ("Spring Cleaning - Patch 1.5.7f1", [], PatchType.PATCH),
        ("Devoid of Liberty: 7.0.0", [], PatchType.MAJOR_UPDATE),
        (
            "HELLDIVERS 2 Devoid of Liberty Update Out Now",
            ["vo_marketing_message"],
            PatchType.MAJOR_UPDATE,
        ),
        (
            "See what's new in The Witcher 3: Wild Hunt — Remastered!",
            ["patchnotes"],
            PatchType.MAJOR_UPDATE,
        ),
        (
            "Major Update #8: Wide Valley, Cows, Cider, Advanced Construction & More",
            ["workshop"],
            PatchType.MAJOR_UPDATE,
        ),
        (
            "A complete overhaul to space arrives in the form of No Man's Sky COSMOS (7.0)",
            [],
            PatchType.MAJOR_UPDATE,
        ),
        ("Hotfix - Patch 1.5.10f1", ["patchnotes"], PatchType.HOTFIX),
        ("The Blood of Dawnwalker - Hotfix 1.0.5", ["patchnotes"], PatchType.HOTFIX),
        ("Save 35% on Manor Lords", ["hide_store"], PatchType.MARKETING),
        (
            "Manor Lords News Roundup at the Hooded Horse Summer Sale",
            ["hide_store"],
            PatchType.MARKETING,
        ),
        ("Cities: Skylines II Merch is here!", [], PatchType.MARKETING),
        (
            "Vote for The Blood of Dawnwalker at the 2026 Golden Joystick Awards!",
            [],
            PatchType.MARKETING,
        ),
        ("The Blood of Dawnwalker - 1 million copies sold", [], PatchType.MARKETING),
        ('"Our Journey Continues" 10th Anniversary Expedition', [], PatchType.EVENT),
        ("Celebrating 10 Years (!) of No Man's Sky", [], PatchType.EVENT),
        # rules-v2: a version reads as a build (3+ parts, a build suffix, or marked as a version)
        ("Machinery of Oppression 6.0.3", ["patchnotes"], PatchType.PATCH),
        ("01.002.105", ["patchnotes"], PatchType.PATCH),
        ("1.5.4f1 - First Frost", [], PatchType.PATCH),
        ("Update Summary (Ver.1.030)", [], PatchType.PATCH),
        ("v1.0 Launch Update - Patch Notes", [], PatchType.MAJOR_UPDATE),
        # Capcom's word for a release: "notice" is not an announcement word
        ("Notice of Update Distribution", ["patchnotes"], PatchType.PATCH),
    ],
)
def test_official_posts_are_classified_by_rules(
    title: str, tags: list[str], expected: PatchType
) -> None:
    result = classify(news(title, tags))

    assert result.patch_type is expected
    assert not result.ambiguous


@pytest.mark.parametrize(
    "title",
    [
        "New BETA version is available for testing (0.8.110)",
        "Small Beta Hotfix 0.8.090",
        "Community Update #31 - Patch 8 Stress Test - Register Now!",
        "Community Update #33 - Patch 8 Stress Test Now Live",
        "House Flipper Remastered Playtests are LIVE!",
        "Friday Facts #444 - 2.1 Experimental release",
    ],
)
def test_test_builds_are_not_public_patches(title: str) -> None:
    result = classify(news(title))

    assert result.patch_type is PatchType.OTHER
    assert result.rule == "test_build"
    assert not result.is_treatment_candidate
    assert not result.ambiguous


@pytest.mark.parametrize(
    "title",
    [
        "Announcing The Witcher 3: Wild Hunt \u2013 Remastered",
        "Hades II v1.0 Coming September 25!",
        "Post-Launch Patch 1 Preview & Notes",  # an opt-in beta; the patch shipped a week later
        "The Showcase for the Free Title Update 3 (Ver. 1.030) is here!",
        "Update Ver. 1.021 \u2014 Maintenance Notice",
        "Introducing Update Ver. 1.041 \u2014 Available Wednesday, February 18",
        "Optimizing Liberty - Incoming Patch: 27th May",
        "Patch Delay Update",
        "Bike Patch - Announcement Post",
        "Dev Diary: Decorations Patch",
        "Detailer\u2019s Patch #2 - Developer Diary",
        "An update regarding the Econonomy 2.0 Patch;",  # Steam's spelling
        "Free Patch and Updated Plans",
        "REDstreams \u2013 Update 2.2 is coming!",
    ],
)
def test_announcements_are_not_releases(title: str) -> None:
    result = classify(news(title))

    assert result.patch_type is PatchType.OTHER
    assert result.rule == "announcement"
    assert not result.ambiguous


def test_feature_names_are_not_versions() -> None:
    diary = classify(news("Economy 2.0 - Part 1"))  # a development diary
    challenge = classify(news("Take Your Shot in Photo Mode Challenge 3.0"))

    assert (diary.patch_type, diary.rule, diary.ambiguous) == (PatchType.OTHER, "no_rule", True)
    assert challenge.patch_type is PatchType.OTHER


@pytest.mark.parametrize(
    ("title", "expected"),
    [  # synthetic: sales milestones, multipliers and counts are not builds
        ("1.2M copies sold - thank you!", PatchType.MARKETING),
        ("1.5 million copies sold", PatchType.MARKETING),
        ("2.5M players!", PatchType.OTHER),
        ("3.0 Million Players!", PatchType.OTHER),
        ("Double XP weekend: 1.5x rewards", PatchType.OTHER),
        ("4.5k Overwhelmingly Positive reviews", PatchType.OTHER),
    ],
)
def test_milestones_are_not_builds(title: str, expected: PatchType) -> None:
    assert classify(news(title)).patch_type is expected


@pytest.mark.parametrize(
    "title",  # synthetic: Steam titles often set the dash before a version as an en or em dash
    ["The Witcher 3 \u2013 4.04 now live", "Hotline \u2014 2.1 notes", "Hotline - 2.1 notes"],
)
def test_any_dash_marks_a_version(title: str) -> None:
    assert classify(news(title)).patch_type is PatchType.PATCH


def test_studio_release_titles_are_per_game() -> None:
    relics = "Introducing...No Man's Sky: RELICS"
    nms = classify(news(relics, appid=NO_MANS_SKY))
    expedition = classify(news("Introducing..The Cursed Expedition!", appid=NO_MANS_SKY))
    elsewhere = classify(news(relics))
    unjust = classify(news("Into the Unjust - Out Now!", appid=HELLDIVERS_2))
    # Synthetic: a paid Warbond in Arrowhead's release words is not an update.
    warbond = classify(news("Truth Enforcers Warbond - Out Now!", appid=HELLDIVERS_2))
    season = classify(news("Season 06: 'Relics of Hoxxes' is NOW LIVE!", appid=DEEP_ROCK_GALACTIC))
    trailer = classify(news("The Season 06 Narrated Trailer is here!", appid=DEEP_ROCK_GALACTIC))
    other_game = classify(news("Resident Evil Requiem out now!"))

    assert (nms.patch_type, nms.rule) == (PatchType.MAJOR_UPDATE, "studio_release_title")
    assert expedition.patch_type is PatchType.EVENT
    assert (elsewhere.patch_type, elsewhere.ambiguous) == (PatchType.OTHER, True)
    assert (unjust.patch_type, unjust.rule) == (PatchType.MAJOR_UPDATE, "studio_release_title")
    assert not warbond.is_treatment_candidate
    assert (season.patch_type, season.rule) == (PatchType.MAJOR_UPDATE, "studio_release_title")
    assert trailer.patch_type is PatchType.MARKETING
    assert other_game.patch_type is PatchType.OTHER


def test_rule_order_where_words_collide() -> None:
    beta_hotfix = classify(news("Small Beta Hotfix 0.8.090"))
    cross_play = classify(news("Community Update #34 - Connecting With Cross-Play & Hotfix #32"))
    hotfix_out = classify(news("Hotfix 5.00c is out now!", ["patchnotes"]))

    assert (beta_hotfix.patch_type, beta_hotfix.rule) == (PatchType.OTHER, "test_build")
    assert cross_play.patch_type is PatchType.HOTFIX
    assert hotfix_out.patch_type is PatchType.HOTFIX


@pytest.mark.parametrize(
    ("title", "feedname"),
    [
        (
            "The Blood of Dawnwalker получила хотфикс 1.0.5 - "
            "разработчики устранили часть статтеров",
            "PlayGround.ru - официальная группа",
        ),
        ("CD Projekt lays out why you should play The Witcher 3 Remastered", "PC Gamer"),
    ],
)
def test_press_articles_are_never_patches(title: str, feedname: str) -> None:
    result = classify(news(title, feedname=feedname))

    assert result.patch_type is PatchType.OTHER
    assert result.rule == "not_official"
    assert not result.ambiguous


def test_hotfix_beats_patch() -> None:
    assert classify(news("Hotfix - Patch 1.5.10f1", ["patchnotes"])).patch_type is PatchType.HOTFIX


def test_patchnotes_tag_alone_is_a_patch() -> None:
    assert classify(news("Tuesday notes", ["patchnotes"])).patch_type is PatchType.PATCH


@pytest.mark.parametrize(
    "title", ["City Corner #12 - Collected Questions", "Introducing..No Man's Sky: The Swarm"]
)
def test_unmatched_items_are_other_and_ambiguous(title: str) -> None:
    result = classify(news(title))

    assert result.patch_type is PatchType.OTHER
    assert result.ambiguous
    assert result.rule == "no_rule"


def test_only_patches_and_major_updates_are_treatment_candidates() -> None:
    candidates = {
        patch_type
        for title, tags in [
            ("Devoid of Liberty: 7.1.1", ["patchnotes"]),
            ("Major Update #8", []),
            ("Hotfix 1.0.5", []),
            ("Save 35% on Manor Lords", []),
            ("10th Anniversary Expedition", []),
            ("City Corner #12", []),
        ]
        for patch_type in [classify(news(title, tags)).patch_type]
        if classify(news(title, tags)).is_treatment_candidate
    }

    assert candidates == {PatchType.PATCH, PatchType.MAJOR_UPDATE}


@pytest.mark.parametrize(
    ("appid", "title", "tags", "expected"),
    [
        # Battlefield 6: only "UPDATE <build>" posts are releases; its status and community posts
        # carry build numbers and the patchnotes tag too.
        (BATTLEFIELD_6, "BATTLEFIELD 6 GAME UPDATE 1.2.1.0", [], PatchType.PATCH),
        (BATTLEFIELD_6, "BATTLEFIELD 6 UPDATE 1.4.2.5", ["patchnotes"], PatchType.PATCH),
        (
            BATTLEFIELD_6,
            "1.4.3.0 Known Issues and Status Roundup - September 16",
            [],
            PatchType.OTHER,
        ),
        (
            BATTLEFIELD_6,
            "Community Update \u2013 Changes to Challenges & Assignments",
            ["patchnotes"],
            PatchType.OTHER,
        ),
        (
            BATTLEFIELD_6,
            "Battlefield 6 and REDSEC Battle Pass Content Update",
            ["patchnotes"],
            PatchType.OTHER,
        ),
        (
            BATTLEFIELD_6,
            "Battlefield 6 Season 2 Official Gameplay Trailer",
            [],
            PatchType.MARKETING,
        ),
        # Path of Exile 2: its patch notes, and the launch-day posts of its big updates (the notes
        # of those come out a week early, and teasers name the version for months).
        (PATH_OF_EXILE_2, "0.5.4b Patch Notes", ["patchnotes"], PatchType.PATCH),
        (PATH_OF_EXILE_2, "0.2.0h Patch Summary", [], PatchType.PATCH),
        (PATH_OF_EXILE_2, "Patch 0.2.1b Live Now", [], PatchType.PATCH),
        (
            PATH_OF_EXILE_2,
            "Path of Exile 2: Forbidden Rites Patch Notes and Item Filter Information",
            [],
            PatchType.PATCH,
        ),
        (
            PATH_OF_EXILE_2,
            "Path of Exile 2: Return of the Ancients Launches Soon",
            [],
            PatchType.MAJOR_UPDATE,
        ),
        (
            PATH_OF_EXILE_2,
            "Path of Exile 2 Fully Releases Soon - What You Need to Know",
            [],
            PatchType.MAJOR_UPDATE,
        ),
        (
            PATH_OF_EXILE_2,
            "Path of Exile 2: Dawn of the Hunt Twitch Drops",
            [],
            PatchType.MAJOR_UPDATE,
        ),
        (
            PATH_OF_EXILE_2,
            "The Third Edict Launch Twitch Drops and New Discord Quest",
            [],
            PatchType.MAJOR_UPDATE,
        ),
        (
            PATH_OF_EXILE_2,
            "Path of Exile 2: The Last of the Druids Launch Twitch Drops and Discord Quest",
            [],
            PatchType.OTHER,
        ),
        (PATH_OF_EXILE_2, "1.0 Loading Screens", [], PatchType.OTHER),
        (PATH_OF_EXILE_2, "Path of Exile 2: 1.0 Full Release FAQ", [], PatchType.OTHER),
        (PATH_OF_EXILE_2, "Patch 0.1.1 Q&A VOD", [], PatchType.OTHER),
        (PATH_OF_EXILE_2, "Path of Exile 2 Content Update 0.2.0 New Teasers", [], PatchType.OTHER),
        (PATH_OF_EXILE_2, "Path of Exile 2 0.4.0d Patch Notes Preview", [], PatchType.OTHER),
        (
            PATH_OF_EXILE_2,
            "Content Update 0.5.0 \u2014 Path of Exile 2: Return of the Ancients",
            [],
            PatchType.OTHER,
        ),
        # Nightreign: the general rules read it.
        (NIGHTREIGN, "ELDEN RING NIGHTREIGN - Patch Notes 1.02", [], PatchType.PATCH),
        (NIGHTREIGN, "Release Note for 2025/12/16", ["patchnotes"], PatchType.PATCH),
        (NIGHTREIGN, "ELDEN RING NIGHTREIGN - Patch 1.02 Release Postponed", [], PatchType.OTHER),
    ],
)
def test_the_games_added_in_december(
    appid: int, title: str, tags: list[str], expected: PatchType
) -> None:
    assert classify(news(title, tags, appid=appid)).patch_type is expected


@pytest.mark.parametrize(
    ("appid", "title", "posted", "contents", "expected"),
    [
        (
            BATTLEFIELD_6,
            "BATTLEFIELD 6 GAME UPDATE 1.1.3.5",
            datetime(2026, 1, 16, 16, tzinfo=UTC),
            "[p]The update will be available on Tuesday, January 20, at 9 AM UTC",
            date(2026, 1, 20),
        ),
        (
            BATTLEFIELD_6,
            "BATTLEFIELD 6 GAME UPDATE 1.1.1.5",
            datetime(2025, 11, 10, 18, tzinfo=UTC),
            "Quality of Life update on [b]11 November at 09:00 UTC[/b]",
            date(2025, 11, 11),
        ),
        (
            BATTLEFIELD_6,
            "BATTLEFIELD 6 GAME UPDATE 2.1.2.5",
            datetime(2026, 11, 25, 16, tzinfo=UTC),
            "2.1.2.5 rolls out tomorrow, Thursday 26th, delivering",
            date(2026, 11, 26),
        ),
        (
            BATTLEFIELD_6,  # synthetic: a past day, then the release after the new year
            "BATTLEFIELD 6 GAME UPDATE 2.2.1.0",
            datetime(2026, 12, 30, 16, tzinfo=UTC),
            "Reported since December 8. The update arrives on January 5.",
            date(2027, 1, 5),
        ),
        (
            BATTLEFIELD_6,  # no day named
            "BATTLEFIELD 6 GAME UPDATE 1.1.3.0",
            datetime(2025, 12, 5, 16, tzinfo=UTC),
            "Ice Lock Empire State. Up to 31 players may join.",
            None,
        ),
        (
            BATTLEFIELD_6,  # synthetic: a day too far to be this update's
            "BATTLEFIELD 6 GAME UPDATE 1.1.3.1",
            datetime(2025, 12, 5, 16, tzinfo=UTC),
            "The season ends on February 30 or February 17.",
            None,
        ),
        (
            PATH_OF_EXILE_2,  # a day named beats "tomorrow", written in the studio's own zone
            "Path of Exile 2 Fully Releases Soon - What You Need to Know",
            datetime(2026, 12, 11, 1, tzinfo=UTC),
            "launching as a free-to-play game tomorrow! It fully releases on December 11th",
            date(2026, 12, 11),
        ),
        (
            NIGHTREIGN,  # a day named for something else, by a studio that doesn't post early
            "ELDEN RING NIGHTREIGN - Patch Notes 1.02",
            datetime(2025, 7, 31, 9, tzinfo=UTC),
            "Next event on August 7",
            None,
        ),
        (
            BATTLEFIELD_6,  # not a patch: no release day
            "Battlefield 6 Free Trial",
            datetime(2026, 3, 17, 9, tzinfo=UTC),
            "Until March 20",
            None,
        ),
    ],
)
def test_a_patch_posted_early_ships_on_the_day_its_notes_name(
    appid: int, title: str, posted: datetime, contents: str, expected: date | None
) -> None:
    result = classify(news(title, appid=appid, contents=contents, posted=posted))

    assert result.release_day == expected


@pytest.mark.parametrize(
    ("title", "posted", "contents", "expected"),
    [
        (  # Monster Hunter Wilds: the release's day in two time zones
            "Update Summary (Ver.1.020)",
            datetime(2025, 6, 27, 17, tzinfo=UTC),
            "[p]You must install the latest version.[/p][h2]Release Date[/h2][p]Monday June 30, "
            "2025 4:30 a.m. UTC (Sunday June 29, 2025 9:30 p.m. PT)[/p][p]Event on July 23.[/p]",
            date(2025, 6, 30),
        ),
        (  # the title says "out now", five days early
            "Free Title Update 4 out now!",
            datetime(2025, 12, 11, 8, tzinfo=UTC),
            "Free Title Update 4 - Ver. 1.040 Launch Date: December 16, 2025 Note: after a pause.",
            date(2025, 12, 16),
        ),
        (  # Cyberpunk 2077
            "Update 2.3 Patch Notes",
            datetime(2025, 7, 16, 16, tzinfo=UTC),
            "[b]Update 2.3 lands tomorrow![/b] Experience Night City in a whole new way.",
            date(2025, 7, 17),
        ),
        (  # The Witcher 3
            "See what's new in The Witcher 3: Wild Hunt - Remastered!",
            datetime(2026, 9, 28, 15, tzinfo=UTC),
            "Wild Hunt - Remastered releases tomorrow, September 29th. It is a free upgrade.",
            date(2026, 9, 29),
        ),
        (  # S.T.A.L.K.E.R. 2, whose update the test on new games dated six days early
            "S.T.A.L.K.E.R. 2: Update 2.0 - Back to the Zone",
            datetime(2026, 8, 14, 12, tzinfo=UTC),
            "Update 2.0 will be released on August 20, free for every owner.",
            date(2026, 8, 20),
        ),
        ("Patch 1.3.0", datetime(2025, 6, 10, 9, tzinfo=UTC), "Tomorrow comes!", None),
        (  # out the day it is posted
            "Patch 7",
            datetime(2024, 9, 5, 9, tzinfo=UTC),
            "Patch 7 releases on PC, today! An event starts on September 9.",
            None,
        ),
        (  # another machine's day
            "Update 48 Now Live on PC",
            datetime(2025, 10, 28, 9, tzinfo=UTC),
            "Now live on PC, and arrives for Xbox and PlayStation consoles November 12.",
            None,
        ),
        (  # far below, the notes give the day of something else
            "Patch 1.7",
            datetime(2026, 3, 17, 9, tzinfo=UTC),
            "Bug fixes. " * 80 + "The new mission releases on March 20.",
            None,
        ),
    ],
)
def test_the_first_lines_give_the_day_of_a_patch_posted_early(
    title: str, posted: datetime, contents: str, expected: date | None
) -> None:
    result = classify(news(title, contents=contents, posted=posted))

    assert result.is_treatment_candidate
    assert result.release_day == expected


@pytest.mark.parametrize(
    "title",
    [
        "Office Evolution & City Stations - Available Now!",
        "Park Adventures is Out Now - Let the Fun Begin!",
        "The Anniversary Event + Skullcrusher DLC are live now!",
        'Expedition 17: "Titan" Now Live!',
        "Path of Exile 2 1.0 Full Release is Here!",
    ],
)
def test_a_title_that_launches_new_content(title: str) -> None:
    assert launches_content(title)


@pytest.mark.parametrize(
    "title",
    [
        "Season 07 is coming to Steam December 3rd",
        "Autumn Sale is live now!",
        "The official Abyss Bar mug Kickstarter is live NOW!",
        "Exclusive Wylder Helmet Replica is Available!",
        "New Displates Are Now Available",
        "From August 4, the game is Available at a New Price",
        "Community Update #33 - Patch 8 Stress Test Now Live",
        "Free Trial Live Now",
        "Global release timings are here!",
        "Weekly Community Spotlight",
    ],
)
def test_a_title_that_launches_nothing_for_the_game(title: str) -> None:
    assert not launches_content(title)


def test_classifier_version_is_recorded() -> None:
    assert CLASSIFIER_VERSION == "rules-v4"


def test_dbt_reads_the_classifier_version_python_writes() -> None:
    # core.fact_patch inner-joins the labels of dbt's var; another version would empty it.
    project = Path(__file__).parents[2] / "dbt" / "dbt_project.yml"
    config = yaml.safe_load(project.read_text(encoding="utf-8"))

    assert config["vars"]["classifier_version"] == CLASSIFIER_VERSION
