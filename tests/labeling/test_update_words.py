"""Which reviews mention an update (ADR-030). The sentences are invented."""

from __future__ import annotations

import pytest

from patchpulse.labeling.update_words import LANGUAGE_WORDS, mentions_release, mentions_update


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("The last update broke my save", "english"),
        ("They NERFED every gun I liked", "english"),
        ("Runs badly since the hot fix", "english"),
        ("Seit dem Update nur noch Ruckler", "german"),
        ("La mise à jour a tout cassé", "french"),
        ("Depuis la MAJ, plus rien ne marche", "french"),
        ("El último parche lo arregló", "spanish"),
        ("A última atualização estragou o jogo", "brazilian"),
        ("После Обновления всё лагает", "russian"),
        ("更新之后就闪退", "schinese"),
        ("最新のアプデで重くなった", "japanese"),
        ("업데이트 이후로 튕김", "koreana"),
        ("Son güncelleme oyunu bozdu", "turkish"),
        # An English word counts in any language, also stuck to letters of another script.
        ("这个update太烂了", "schinese"),
        ("Nach dem Patch besser", "klingon"),
    ],
)
def test_a_review_that_mentions_an_update_counts(text: str, language: str) -> None:
    assert mentions_update(text, language)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Great game, forty hours in", "english"),
        ("The combat is dispatched with style", "english"),  # "patch" inside a longer word
        ("Major disappointment", "french"),  # "maj" inside a longer word
        ("Очень хорошая игра", "russian"),
        ("更新", "english"),  # another language's word, in a review Steam calls English
        ("", "english"),
    ],
)
def test_other_reviews_dont(text: str, language: str) -> None:
    assert not mentions_update(text, language)


def test_the_big_languages_have_their_own_words() -> None:
    assert {"schinese", "russian", "spanish", "brazilian", "german", "french"} <= set(
        LANGUAGE_WORDS
    )


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Season 6 is great", "english"),
        ("not worth it as a DLC", "english"),
        ("since 4.0 it crashes", "english"),
        ("Новый сезон хуже", "russian"),
        ("эта лига хуже", "russian"),
        ("без ДЛС скучно", "russian"),
        ("这个赛季很差", "schinese"),
        ("la extensión, digo la expansión, es corta", "spanish"),
    ],
)
def test_new_content_counts_by_the_name_players_give_it(text: str, language: str) -> None:
    assert mentions_release(text, language)


@pytest.mark.parametrize("text", ["seasoned players only", "10.05 euros", "the 1.0.2 build", "fun"])
def test_other_words_and_small_versions_are_not_new_content(text: str) -> None:
    assert not mentions_release(text, "english")
