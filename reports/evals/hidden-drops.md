# How often a report sees a drop we hid

Made by `scripts/hidden_drops.py`, with the verdict rules v3 and seed 20261227. We take days of our games on which nothing came out, turn positive reviews into negative ones for 14 days until the share is down by a known number of points, and see what a report would say.

| Drop we hid | Days | Called a clear change | 95% range | Of these, a rise | With the day it started | That day right, within 3 days |
|---|---|---|---|---|---|---|
| none | 7,358 | 5.5% | | | | |
| 2 points | 1,000 | 5% | 3% to 7% | 17 | 18% | 67% |
| 5 points | 1,000 | 43% | 39% to 48% | 6 | 30% | 98% |
| 10 points | 1,000 | 76% | 72% to 80% | 3 | 54% | 98% |
| 20 points | 1,000 | 91% | 88% to 93% | 2 | 80% | 99% |

## Game by game

Why a drop of 20 points goes unseen: the report says it has too few past weeks to tell, or the game moves that much by itself.

| Game | Days | 2 points | 5 points | 10 points | 20 points | 20 points: not enough data | 20 points: no clear change |
|---|---|---|---|---|---|---|---|
| Cities: Skylines II | 108 | 8% | 17% | 53% | 91% | 7 | 3 |
| Baldur's Gate 3 | 101 | 0% | 65% | 96% | 96% | 4 | 0 |
| Hades II | 97 | 2% | 44% | 98% | 99% | 1 | 0 |
| Manor Lords | 86 | 12% | 47% | 81% | 94% | 5 | 0 |
| No Man's Sky | 81 | 7% | 42% | 91% | 96% | 3 | 0 |
| The Witcher 3: Wild Hunt | 79 | 3% | 70% | 92% | 92% | 6 | 0 |
| Cyberpunk 2077 | 74 | 1% | 69% | 93% | 93% | 5 | 0 |
| Path of Exile 2 | 74 | 12% | 14% | 38% | 80% | 6 | 9 |
| Deep Rock Galactic | 72 | 1% | 64% | 97% | 97% | 2 | 0 |
| Elden Ring Nightreign | 68 | 9% | 35% | 65% | 87% | 3 | 6 |
| Clair Obscur: Expedition 33 | 64 | 2% | 62% | 95% | 95% | 3 | 0 |
| Monster Hunter Wilds | 51 | 4% | 8% | 25% | 86% | 3 | 4 |
| Helldivers 2 | 30 | 7% | 7% | 13% | 57% | 1 | 12 |
| The Blood of Dawnwalker | 9 | 0% | 11% | 22% | 33% | 6 | 0 |
| Battlefield 6 | 6 | 0% | 0% | 17% | 83% | 1 | 0 |

## The 181 updates

| Level | Updates |
|---|---|
| clear | 25 |
| back | 8 |
| none | 141 |
| no_data | 7 |

## What to know

- **Not held out.** These are the 15 games the rules were chosen on.
- Under 5 points nothing is called clear, by the rule itself. The game's own moves can still add to a small drop.
- A clear change on an ordinary day isn't always wrong: something we don't follow can have happened. It still sets how much one change can be trusted.
- A real drop can grow or fade, and brings its own topics and playtimes. These start in full and stay for two weeks, so they are easier to see.
- Days with too few reviews or past weeks to tell count as not called clear.
- The row without a drop and the updates come from the verdict check ([dates](../../evals/dates/about.yaml)), which runs on every pull request that touches the rules.
