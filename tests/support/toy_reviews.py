"""Invented reviews whose aspects follow from their words, for the students' tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.s0 import S0Params

SMALL_S0 = S0Params(hash_bits=12)  # trains in a fraction of the default's time

WORDS: dict[str, tuple[str, ...]] = {
    "performance": ("fps drops", "stutters", "laggy frames"),
    "stability_bugs": ("crashes", "buggy mess", "glitches everywhere"),
    "balance_difficulty": ("overpowered weapons", "nerfed", "unbalanced builds"),
    "gameplay_design": ("satisfying combat", "level design", "quest structure"),
    "enjoyment": ("so boring", "addictive", "had a blast"),
    "content": ("new maps", "more missions", "endgame grind"),
    "mods": ("mod support", "workshop mods", "modding tools"),
    "monetization": ("microtransactions", "battle pass", "pay to win"),
    "online_servers": ("server down", "matchmaking queue", "disconnects online"),
    "community": ("toxic players", "friendly teammates", "cheaters everywhere"),
    "story_characters": ("great story", "lore characters", "voice acting"),
    "graphics_sound": ("gorgeous visuals", "soundtrack slaps", "art style"),
    "ux_controls": ("clunky controls", "menu ui", "keybinds"),
    "access_drm": ("region locked", "drm launcher", "account required"),
    "developer_trust": ("devs lied", "studio listens", "broken promises"),
}
FILLER = ("honestly", "i think", "after hours", "the game", "overall", "today")


def toy_reviews(n: int, *, seed: int) -> tuple[list[str], NDArray[np.bool_]]:
    """`n` reviews, each about one or two aspects (one in ten about none)."""
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels = np.zeros((n, len(ASPECTS)), dtype=bool)
    for row in range(n):
        if row % 10 == 9:
            texts.append(" ".join(rng.choice(FILLER, size=3)))
            continue
        chosen = rng.choice(len(ASPECTS), size=1 + row % 2, replace=False)
        parts = [str(rng.choice(FILLER))]
        for index in chosen:
            labels[row, index] = True
            parts.append(str(rng.choice(WORDS[ASPECTS[index]])))
        texts.append(" ".join(parts))
    return texts, labels
