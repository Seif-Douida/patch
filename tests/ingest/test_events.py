"""Free days, going free to play and new prices, found in a game's own Steam posts. The sentences
are the studios' own unless said otherwise."""

from __future__ import annotations

from datetime import date

import pytest

from patchpulse.ingest.events import (
    Announcement,
    Event,
    EventKind,
    GameEvent,
    find_events,
    join_events,
)

FREE, F2P, PRICE = "free_days", "free_to_play", "new_price"
PATH2, BF6, CITIES2 = "Path of Exile 2", "Battlefield 6", "Cities: Skylines II"
SKY, WILDS, DEEP = "No Man's Sky", "Monster Hunter Wilds", "Deep Rock Galactic"


def day(text: str) -> date:
    return date.fromisoformat(text)


def found(
    game: str, posted: str, body: str = "", title: str | None = None
) -> list[tuple[str, str | None, str | None]]:
    # A sentence on its own is read under a title that names the game.
    title = f"{game} news" if title is None else title
    events = find_events(title, body, posted=day(posted), game=game)
    return [
        (
            e.kind.value,
            None if e.first is None else e.first.isoformat(),
            None if e.last is None else e.last.isoformat(),
        )
        for e in events
    ]


@pytest.mark.parametrize(
    ("game", "posted", "text", "expected"),
    [
        (
            PATH2,
            "2025-08-20",
            "Path of Exile 2 for Free on August 29 - September 1 PDT",
            (FREE, "2025-08-29", "2025-09-01"),
        ),
        (
            PATH2,
            "2025-12-12",
            "[h2]Free Weekend December 12 11AM - December 15 11AM PST[/h2][p]\nTo celebrate",
            (FREE, "2025-12-12", "2025-12-15"),
        ),
        (
            PATH2,
            "2025-12-10",
            "Play Path of Exile 2 for free this weekend (December 12 - 15 PST) on all available "
            "platforms and earn new cosmetic microtransactions!",
            (FREE, "2025-12-12", "2025-12-15"),
        ),
        (
            PATH2,
            "2026-05-24",
            "Dive into Path of Exile 2: Return of the Ancients during the Free Weekend from May "
            "29, 1PM PDT to June 1, 1PM PDT!",
            (FREE, "2026-05-29", "2026-06-01"),
        ),
        (
            BF6,
            "2025-11-21",
            "Plus, from Nov 25 - Dec 2, ultimate all-out warfare is free for everyone during our "
            "Battlefield 6 Free Trial.",
            (FREE, "2025-11-25", "2025-12-02"),
        ),
        (
            BF6,
            "2026-03-13",
            "From March 17-24, Battlefield 6 will be free* for all players.",
            (FREE, "2026-03-17", "2026-03-24"),
        ),
        (
            BF6,
            "2026-03-16",
            "deploy into 6 modes and 4 maps during the Battlefield 6 Free Trial*, available March "
            "17 to March 24.",
            (FREE, "2026-03-17", "2026-03-24"),
        ),
        (
            BF6,
            "2026-06-26",
            "[b]Battlefield 6 Free Trial[/b] [/p][p]From June 30 to July 6, Battlefield 6 will be "
            "free to play for a limited time.* Jump into 5 modes across 4 maps",
            (FREE, "2026-06-30", "2026-07-06"),
        ),
        (
            BF6,
            "2026-11-09",
            "From November 13 - 16, Battlefield 6 is FREE TO PLAY* in Las Vegas.",
            (FREE, "2026-11-13", "2026-11-16"),
        ),
        (
            BF6,
            "2026-12-07",
            "[b]BATTLEFIELD 6 FREE TRIAL DECEMBER 11-14[/b][/p][p]",
            (FREE, "2026-12-11", "2026-12-14"),
        ),
        (
            BF6,
            "2026-06-30",
            "Now until July 6, experience 5 modes and 4 maps, including Cairo Bazaar and Tactical "
            "Obliteration, during the Battlefield 6 Free Trial.",
            (FREE, "2026-06-30", "2026-07-06"),
        ),
        (
            BF6,
            "2026-09-15",
            "Until Sept 22, experience ultimate all-out warfare for free during the Battlefield 6 "
            "Free Trial.",
            (FREE, None, "2026-09-22"),
        ),
        (
            BF6,
            "2026-10-16",
            "To give you enough time to really dig in, we are extending the Free Trial Period to "
            "[b]Tuesday, October 20 at 5 PM UTC/ 10 AM PDT/ 1 PM EDT/ 6 PM CEST.[/b]",
            (FREE, None, "2026-10-20"),
        ),
        (BF6, "2026-03-20", "Free Trial ends Mar 24.", (FREE, None, "2026-03-24")),
        (
            BF6,
            "2026-11-13",
            "Go on a tear during the Battlefield 6 Free Trial, live now.",
            (FREE, "2026-11-13", None),
        ),
        (
            CITIES2,
            "2026-11-13",
            "[h3]Free to Play Days[/h3][p]We have been talking quite a bit about the improvements "
            "we have made for Cities: Skylines II, and you might be wondering, what for? Starting "
            "today, November 12th, the game will be free to play on Steam for a few days.[/p]",
            (FREE, "2026-11-12", None),
        ),
        (
            SKY,
            "2024-02-15",
            "The Omega Expedition runs for 4 weeks from Thursday 15th February and is free to "
            "play for the first weekend until Monday 19th February.",
            (FREE, "2024-02-15", "2024-02-19"),
        ),
        (
            DEEP,
            "2019-09-12",
            "The Free Weekend runs until September 16, 5PM UTC.",
            (FREE, None, "2019-09-16"),
        ),
        (
            DEEP,
            "2022-02-24",
            "Oh, and also, Deep Rock Galactic is having a Free Weekend so now is the perfect time "
            "to get that friend to jump in and mine some Morkite together.",
            (FREE, "2022-02-24", None),
        ),
        (
            PATH2,
            "2026-08-25",
            "Path of Exile 2 launches as a fully free-to-play action RPG on December 11 (PST)!",
            (F2P, "2026-12-11", None),
        ),
        (
            PATH2,
            "2026-09-24",
            "experience Path of Exile 2 on Steam Deck today by purchasing the Early Access Key, "
            "or play as the Duelist when Path of Exile 2 becomes free to play on December 11 PST.",
            (F2P, "2026-12-11", None),
        ),
        (
            PATH2,
            "2026-12-11",
            "Path of Exile 2 is finally leaving Early Access and launching as a free-to-play game "
            "tomorrow!",
            (F2P, "2026-12-12", None),  # their tomorrow is our today: joined with other posts
        ),
        (
            WILDS,
            "2026-08-04",
            "From August 4, Monster Hunter Wilds is Available at a New Price",
            (PRICE, "2026-08-04", None),
        ),
        (
            WILDS,
            "2026-07-14",
            "In addition, the Monster Hunter Wilds base game will receive a permanent MSRP "
            "reduction starting August 4, 2026.",
            (PRICE, "2026-08-04", None),
        ),
        (
            DEEP,
            "2019-03-21",
            "As we mentioned during the One Year celebrations, we\u2019ll be raising the price of "
            "the game to $29.99/\u20ac27.99/\u00a324.99 on March 28th!",
            (PRICE, "2019-03-28", None),
        ),
    ],
)
def test_the_studios_own_words(
    game: str, posted: str, text: str, expected: tuple[str, str | None, str | None]
) -> None:
    assert found(game, posted, text) == [expected]


def test_a_title_is_read_like_a_sentence() -> None:
    title = "Watch GGG Live on December 4 PST - Free Weekend on December 12 - 15 PST"
    body = "Path of Exile 2: The Last of the Druids is coming."
    assert found(PATH2, "2025-11-20", body, title) == [(FREE, "2025-12-12", "2025-12-15")]
    live = found(BF6, "2026-06-30", "Now until July 6.", "Battlefield 6 Free Trial Live Now")
    assert live == [(FREE, "2026-06-30", None)]


@pytest.mark.parametrize(
    ("game", "posted", "text"),
    [
        # Another game, on this game's page.
        (
            CITIES2,
            "2026-03-02",
            "We\u2019re kicking things off with a [b]Free-to-Play weekend for Cities: Skylines on "
            "Steam from March 5th to 9th[/b].",
        ),
        (
            CITIES2,
            "2025-03-10",
            "Cities: Skylines will have a Steam Free-to-Play period from March 20th to March 24th.",
        ),
        (
            WILDS,
            "2026-02-06",
            "A free trial for Monster Hunter Stories 3: Twisted Reflection lets you get a taste of "
            "the game before its March 13, 2026 release.",
        ),
        (DEEP, "2026-05-20", "Rogue Core has a free weekend from May 22 to May 25."),  # invented
        # Another shop or machine.
        (SKY, "2026-12-23", "iPhone and iPad owners can play the free trial now."),
        (SKY, "2026-10-28", "It\u2019s free to try right now on the App Store."),
        # A part of the game: a mode, an item, a demo, a trial inside it.
        (
            BF6,
            "2025-10-28",
            "At launch, the free-to-play REDSEC experience will feature a Battle Royale mode built "
            "on Battlefield DNA.",
        ),
        (BF6, "2025-10-28", "Battlefield REDSEC becomes free to play on October 28."),  # invented
        (BF6, "2026-03-13", "Corrected Free Mode Trials timer not updating in real time."),
        (
            BF6,
            "2025-11-24",
            "Until November 30, you can unlock the \u201cLethal Force\u201d Weapon Package just by "
            "logging into Battlefield REDSEC - one more reason to jump into the Free Trial!",
        ),
        (
            WILDS,
            "2026-09-17",
            "\u2013 Character Edit Voucher: Single Voucher (Free Trial Version), until October 5",
        ),
        (
            WILDS,
            "2026-08-05",
            "Play the prologue of Monster Hunter Wilds through Chapter 1-3 for free.",
        ),
        (
            "Manor Lords",
            "2022-09-13",
            "I'm very excited to announce that during the Steam Next Fest (3-10 October) you'll be "
            "able to try the citybuilding part of Manor Lords for free!",
        ),
        (PATH2, "2025-02-07", "The Trial of Chaos is free of bosses from February 10 to 12."),
        (
            SKY,
            "2024-12-12",
            "The Starborn Phoenix is free to claim on Steam right now, until 10:00 PT on Dec 19th "
            "- even if you don\u2019t own No Man\u2019s Sky.",
        ),
        # An update that costs nothing is an ordinary update.
        (SKY, "2025-03-26", "It is available to download free to existing players from today."),
        ("The Witcher 3", "2022-11-23", "The free next-gen update is coming on December 14th!"),
        # Gifts.
        (
            PATH2,
            "2025-10-10",
            "Hideout and Pets Weekend Sale - Get a Free Mystery Box When You Spend Points",
        ),
        # Free to play, said of something else or of nobody knows when.
        (SKY, "2024-02-15", "There are no microtransactions, no free to play mechanics from today"),
        (
            PATH2,
            "2025-08-20",
            "When the Free Weekend ends, you can continue playing by purchasing an Early Access "
            "key or by waiting until Path of Exile 2 becomes free to play at full release.",
        ),
        (BF6, "2026-03-12", "Battlefield 6 Free Trial Coming Soon"),
        # A sale is the calendar's and the discounts' business, and a shop inside the game its own.
        (DEEP, "2026-06-25", "Huge price drop: Deep Rock Galactic is 70% off until July 9!"),
        ("Hades II", "2025-12-22", "you can get Hades II for 25% off \u2014 its lowest price yet!"),
        ("Cyberpunk 2077", "2021-08-17", "Adjusted price of the Sensory Amplifier from August 17."),
        (
            DEEP,
            "2020-04-29",
            "We have decided to stick to the price we set a year ago, so the game will NOT "
            "increase in price for launch on May 13.",
        ),
    ],
)
def test_what_isnt_an_event(game: str, posted: str, text: str) -> None:
    assert found(game, posted, text) == []


HELL = "Helldivers 2"


@pytest.mark.parametrize(
    "text",
    [
        # A thing that comes to the game for free, a prize, a friend's pass.
        "The Truth Enforcers cape is available in Helldivers 2 for free until May 5.",
        "Two new maps are coming to Helldivers 2 for free from May 1 to May 5.",
        "Join the giveaway for a chance to win Helldivers 2 for free, until May 5.",
        "With a Friend Pass, your friends play Helldivers 2 for free until May 5.",
        # A mode, a test, a part.
        "The arcade mode is free to play until May 5.",
        "The open beta of Helldivers 2 is free to play from May 1 to May 5.",
        "Try the first part of Helldivers 2 for free during Steam Next Fest, May 1 to May 5.",
        # Something else's trial, someone else's game.
        "Claim a free trial of Discord Nitro from May 1 to May 5.",
        "Our friends hold a free weekend for Manor Lords from May 1 to May 5.",
        # Words that only look like it.
        "Season 3 launches on May 5 for free-to-play players.",
        "Helldivers 2 is free until June 30 for those who own the Super Citizen Edition.",
        # Prices that aren't the game's normal price.
        "The price change of the game's capes takes effect on May 5.",
        "A price adjustment of Helldivers 2 in several regions takes effect on May 5.",
        "Helldivers 2 has a new price, 40% off, from May 5.",
    ],
)
def test_other_ways_to_be_fooled(text: str) -> None:  # all invented
    assert found(HELL, "2026-05-01", text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Play Helldivers 2 for free this weekend and save 50% until May 12!",
            (FREE, "2026-05-01", None),
        ),
        (
            "Helldivers 2 is free for everyone from 10 AM PT on May 1 until 10 AM PT on May 5.",
            (FREE, "2026-05-01", "2026-05-05"),
        ),
        ("The price of Helldivers 2 will increase on May 5.", (PRICE, "2026-05-05", None)),
        (
            "Helldivers 2 x Killzone: play Helldivers 2 for free from May 1 to May 5.",
            (FREE, "2026-05-01", "2026-05-05"),
        ),
        (
            "The next season comes in May. The free weekend runs until May 5.",
            (FREE, None, "2026-05-05"),
        ),
        ("On May 5 we're lowering the base price of the game.", (PRICE, "2026-05-05", None)),
        ("Helldivers 2's price goes up to $49.99 on May 5.", (PRICE, "2026-05-05", None)),
        ("We're going free to play on May 5!", (F2P, "2026-05-05", None)),
    ],
)
def test_other_ways_to_say_it(text: str, expected: tuple[str, str, str | None]) -> None:
    assert found(HELL, "2026-05-01", text) == [expected]  # all invented


@pytest.mark.parametrize(
    ("posted", "words", "first", "last"),
    [
        ("2026-12-28", "from December 30 to January 2", "2026-12-30", "2027-01-02"),
        ("2026-12-28", "from January 2 to January 5", "2027-01-02", "2027-01-05"),
        ("2026-04-28", "from May 1st to the 4th of May", "2026-05-01", "2026-05-04"),
        ("2026-04-28", "from 1 to 4 May", "2026-05-01", "2026-05-04"),
        ("2026-04-28", "from 1\u20134 May 2026", "2026-05-01", "2026-05-04"),
        (
            "2026-04-28",
            "from Friday, May 1, 2026 through May 4",
            "2026-05-01",
            "2026-05-04",
        ),
        ("2026-04-28", "starting today", "2026-04-28", None),
        ("2026-04-28", "starting May 1", "2026-05-01", None),
    ],
)
def test_dates_as_studios_write_them(posted: str, words: str, first: str, last: str | None) -> None:
    text = f"Manor Lords has a free weekend {words}."  # invented
    assert found("Manor Lords", posted, text) == [(FREE, first, last)]


def test_another_game_on_this_games_page() -> None:
    first = "The Witcher 3 is on sale, and The Witcher 2 is free until May 5."  # invented
    assert found("The Witcher 3: Wild Hunt", "2026-05-01", first) == []
    tenants = "The Tenants' Free Trial is out NOW!"
    assert found("House Flipper", "2021-03-09", tenants, tenants) == []
    # Even when the post names this game.
    assert found("House Flipper", "2021-03-09", tenants) == []
    morta = "Everyone willing to try it can now download the game for free for a limited time."
    title = "Children of Morta: Welcome to Online Co-op in the Fellowship of the Sanctuary"
    assert found("Frostpunk", "2022-02-14", morta, title) == []
    # "The game" is the one named before it, not after.
    late = f"{morta} From the publisher of Frostpunk."  # invented
    assert found("Frostpunk", "2022-02-14", late, title) == []


def test_the_game_is_the_one_the_post_named_before() -> None:
    body = "[p]We improved Manor Lords.[/p][p]The game is free until May 5.[/p]"  # invented
    assert found("Manor Lords", "2026-05-01", body, "News") == [(FREE, None, "2026-05-05")]


@pytest.mark.parametrize(
    ("game", "said"),
    [
        ("Clair Obscur: Expedition 33", "Expedition 33"),
        ("The Witcher 3: Wild Hunt", "Witcher 3"),
        ("Cities: Skylines II", "Cities Skylines II"),
        ("No Man's Sky", "NO MAN\u2019S SKY"),
        ("Helldivers 2", "HELLDIVERS\u2122 2"),
        ("Clair Obscur: Expedition 33", "the expedition of Clair Obscur: Expedition 33"),
    ],
)
def test_the_names_a_game_goes_by(game: str, said: str) -> None:
    text = f"Play {said} for free until May 5."  # invented
    assert found(game, "2026-05-01", text, "News") == [(FREE, None, "2026-05-05")]


def test_players_called_by_the_games_name() -> None:
    text = "Attention, Helldivers! Helldivers 2 is free until May 5, Helldivers!"  # invented
    assert found(HELL, "2026-05-01", text, "Helldivers, assemble") == [(FREE, None, "2026-05-05")]


def test_free_to_play_for_a_while_is_free_days() -> None:
    text = "Cities: Skylines is now Free-To-Play on Steam for a limited period!"
    assert found("Cities: Skylines", "2025-03-20", text) == [(FREE, "2025-03-20", None)]
    # Said without the limit, while other posts give it (invented).
    weekend = Event(EventKind.FREE_DAYS, day("2025-03-20"), day("2025-03-24"))
    now = Event(EventKind.FREE_TO_PLAY, day("2025-03-20"), None)
    later = Event(EventKind.FREE_TO_PLAY, day("2026-09-01"), None)
    joined = join_events(
        [
            Announcement(day("2025-03-10"), (weekend,), "a"),
            Announcement(day("2025-03-20"), (now,), "b"),
            Announcement(day("2026-08-01"), (later,), "c"),
        ]
    )
    assert joined == (
        GameEvent(EventKind.FREE_DAYS, day("2025-03-20"), day("2025-03-24"), "a"),
        GameEvent(EventKind.FREE_TO_PLAY, day("2026-09-01"), None, "c"),
    )


def test_months_of_free_days_are_a_misreading() -> None:
    text = "Free weekend news: the season runs from March 3 to June 30."  # invented
    assert found("Manor Lords", "2026-03-01", text) == []


def test_what_several_posts_say_is_one_event() -> None:
    def said(posted: str, body: str) -> Announcement:
        events = find_events(f"{BF6} news", body, posted=day(posted), game=BF6)
        return Announcement(day(posted), events, f"https://example.org/{posted}")

    joined = join_events(
        [
            said("2026-10-16", "we are extending the Free Trial Period to Tuesday, October 20"),
            said("2026-10-12", "From October 15-19, Battlefield 6 will also be free to play for a "
                 "limited time on Steam*"),
            said("2026-11-13", "Go on a tear during the Battlefield 6 Free Trial, live now."),
            said("2026-11-09", "From November 13 - 16, Battlefield 6 is FREE TO PLAY* in Las "
                 "Vegas."),
            said("2026-11-20", "Nothing here."),
        ]
    )  # fmt: skip

    assert [(e.kind.value, e.first, e.last, e.gid[-10:]) for e in joined] == [
        (FREE, day("2026-10-15"), day("2026-10-20"), "2026-10-12"),
        (FREE, day("2026-11-13"), day("2026-11-16"), "2026-11-09"),
    ]


def test_a_day_that_is_only_implied_gives_way_to_a_named_one() -> None:
    # "Until March 24", posted on the 20th, doesn't mean that it began on the 20th.
    free = EventKind.FREE_DAYS
    ending = Announcement(day("2026-03-20"), (Event(free, None, day("2026-03-24")),), "b")
    alone = join_events([ending])
    assert alone == (GameEvent(free, day("2026-03-20"), day("2026-03-24"), "b"),)
    named = Announcement(day("2026-03-12"), (Event(free, day("2026-03-17"), None),), "a")
    assert join_events([ending, named]) == (
        GameEvent(free, day("2026-03-17"), day("2026-03-24"), "a"),
    )


def test_going_free_to_play_happens_once() -> None:
    texts = {
        "2026-08-25": "Path of Exile 2 launches as a fully free-to-play action RPG on December 11!",
        "2026-12-11": "Path of Exile 2 is launching as a free-to-play game tomorrow!",
    }
    joined = join_events(
        Announcement(day(d), find_events(f"{PATH2} news", t, posted=day(d), game=PATH2), d)
        for d, t in texts.items()
    )
    assert [(e.kind.value, e.first, e.last, e.gid) for e in joined] == [
        (F2P, day("2026-12-11"), None, "2026-08-25")
    ]
