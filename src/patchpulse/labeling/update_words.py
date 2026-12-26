"""Whether a review mentions an update (ADR-030): a word for "update" or "patch", in the language
Steam gives for the review or in English, which players use in every language.

A count, not a reading: "this update broke it" and "no update for months" both count. That is
enough to hold a verdict back when an update's reviews barely mention it, and not enough to credit
an update with anything. The 10-point line the verdict draws on these counts was measured with
exactly this list (25 December 2026): a change to it needs a new WORDS_VERSION, which counts every
day again, and a new measurement.
"""

from __future__ import annotations

import re

WORDS_VERSION = "w1"

_ENGLISH = r"\b(?:updat(?:e|es|ed|ing)|patch(?:es|ed|ing)?|hot ?fix(?:es|ed)?|nerf(?:s|ed|ing)?)\b"
# By Steam's language codes; the stems cover each language's endings.
LANGUAGE_WORDS = {
    "arabic": "تحديث|باتش",
    "brazilian": "atualiza",
    "bulgarian": "ъпдейт|пач|актуализац|обновлен",
    "czech": "aktualizac|záplat|updat|patch",
    "danish": "opdatering|patch",
    "dutch": "geüpdate|updates?",
    "finnish": "päivity|päivitt",
    "french": r"mises? [aà] jour|(?a:\b)m[aà]j(?a:\b)",
    "german": "aktualisierung|updates?|gepatcht|patches",
    "greek": "ενημέρωσ|ενημερώσ|αναβάθμισ",
    "hungarian": "frissítés|patch",
    "indonesian": "pembaruan|perbaruan",
    "italian": "aggiornament",
    "japanese": "アップデート|アプデ|パッチ|更新|ナーフ|弱体化",
    "koreana": "업데이트|업뎃|패치|너프",
    "latam": "actualizaci|actualizad|parche",
    "norwegian": "oppdatering|patch",
    "polish": "aktualizacj|łatk|łatce|apdejt|patch|znerf",
    "portuguese": "atualiza|actualiza",
    "romanian": "actualizar|patch",
    "russian": "обнов|патч|апдейт|нерф|хотфикс",
    "schinese": "更新|补丁|版本|削弱|热修",
    "spanish": "actualizaci|actualizad|parche",
    "swedish": "uppdatering|patch",
    "tchinese": "更新|補丁|版本|削弱|改版",
    "thai": "อัปเดต|อัพเดท|อัพเดต|อัปเดท|แพตช์|แพทช์|แพทซ์",
    "turkish": r"güncelleme|(?a:\b)yama|guncelleme",
    "ukrainian": "оновлен|патч|апдейт|нерф",
    "vietnamese": "cập nhật|bản vá",
}
# ASCII word edges: "update" stuck to Chinese characters is still the English word.
_IN_ENGLISH = re.compile(_ENGLISH, re.IGNORECASE | re.ASCII)
_IN_LANGUAGE = {code: re.compile(words, re.IGNORECASE) for code, words in LANGUAGE_WORDS.items()}


def mentions_update(text: str, language: str) -> bool:
    own = _IN_LANGUAGE.get(language)
    return bool(_IN_ENGLISH.search(text) or (own is not None and own.search(text)))


# New content by the names players give it: a season or an expansion often isn't called an update.
# Counted apart, for a rule still being tried on other games (pipeline/mention_history.py): the
# nightly counts and WORDS_VERSION don't use it.
_RELEASE_ENGLISH = (
    r"\b(?:dlcs?|expansions?|seasons?|leagues?|remaster(?:ed)?|[1-9]\d?\.0(?!\.?\d))\b"
)
RELEASE_WORDS = {
    "brazilian": "expansão|expansões|temporada|\\bliga\\b",
    "czech": "rozšířen|datadisk|sezón",
    "dutch": "uitbreiding|seizoen",
    "french": "extension|saison|\\bligue",
    "german": "erweiterung|saison|\\bliga\\b",
    "italian": "espansion|stagion|\\blega\\b",
    "japanese": "拡張|シーズン|リーグ",
    "koreana": "확장팩|시즌|리그",
    "latam": "expansi[oó]n|temporada|\\bliga\\b",
    "polish": "dodat(?:ek|ku|kiem|ki)\\b|sezon|\\blig[aęi]\\b",
    "portuguese": "expansão|expansões|temporada|\\bliga\\b",
    "russian": r"дополнени|сезон|(?:\b)лиг[аеиу]\b|(?:\b)длс(?:\b)",
    "schinese": "资料片|赛季|扩展包|新联盟",
    "spanish": "expansi[oó]n|temporada|\\bliga\\b",
    "tchinese": "資料片|賽季|擴充|新聯盟",
    "thai": "ภาคเสริม|ซีซั่น|ซีซัน",
    "turkish": "genişleme|sezon|ek paket",
    "ukrainian": r"доповненн|сезон|(?:\b)ліг[аиу]\b",
}
_IN_RELEASE_ENGLISH = re.compile(_RELEASE_ENGLISH, re.IGNORECASE | re.ASCII)
_IN_RELEASE = {code: re.compile(words, re.IGNORECASE) for code, words in RELEASE_WORDS.items()}


def mentions_release(text: str, language: str) -> bool:
    """A season, a league, an expansion, a DLC or a round version ("4.0")."""
    own = _IN_RELEASE.get(language)
    return bool(_IN_RELEASE_ENGLISH.search(text) or (own is not None and own.search(text)))
