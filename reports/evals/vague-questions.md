# How often Ask finds a change inside a vague question's days

Made by `scripts/vague_questions.py`, with the verdict rules v3 and seed 20270101. "Why did reviews drop in October?" names a month. When the month shows no clear change and the page of an update inside it does, Ask answers for that update's days. Several updates give chance several tries, so we asked about every month of our 15 games that shows no clear change, once with the updates that came out and once with pretend updates on days when nothing did.

| | With its updates | Moved | With pretend ones | Moved |
|---|---|---|---|---|
| the whole month | 112 | 15.2% | 724 | 4.4% |
| day 1 to 14 | 65 | 6.2% | 1,008 | 2.8% |
| day 17 to the end | 69 | 8.7% | 932 | 2.9% |
| All | 246 | 11.0% | 2,664 | 3.3% |
| 95% range | | 5.9% to 16.8% | | 2.2% to 4.5% |

| Mark, written down before the first measurement | Result | |
|---|---|---|
| Pretend updates move at most 10% | 3.3% | pass |
| Real ones move at least 2 times as many | 3.4 times | pass |

The two groups don't hold the same games: one with an update every week has few days without any. With each game weighing the same in both, it is 11.0% against 6.3%, or 1.7 times. Counted that way the second mark is missed; it was written without saying how to weigh the games.

## Game by game

| | With its updates | Moved | With pretend ones | Moved |
|---|---|---|---|---|
| Helldivers 2 | 47 | 0.0% | 64 | 10.9% |
| Battlefield 6 | 31 | 9.7% | 16 | 12.5% |
| Cities: Skylines II | 29 | 20.7% | 232 | 8.2% |
| No Man's Sky | 20 | 0.0% | 200 | 0.0% |
| Deep Rock Galactic | 20 | 10.0% | 224 | 0.4% |
| Monster Hunter Wilds | 20 | 25.0% | 128 | 3.1% |
| Path of Exile 2 | 17 | 23.5% | 168 | 7.7% |
| Hades II | 14 | 0.0% | 248 | 1.2% |
| Clair Obscur: Expedition 33 | 14 | 14.3% | 168 | 2.4% |
| Cyberpunk 2077 | 10 | 0.0% | 268 | 0.0% |
| Manor Lords | 10 | 50.0% | 200 | 11.5% |
| Elden Ring Nightreign | 9 | 0.0% | 156 | 5.8% |
| Baldur's Gate 3 | 3 | 0.0% | 296 | 0.7% |
| The Blood of Dawnwalker | 2 | 0.0% | 16 | 0.0% |

## What to know

- **Not held out.** These are the 15 games the verdict's rules were chosen on.
- Every change Ask finds this way is one the update's own page already shows. The rule adds no verdict, it only points to one.
- A change after a pretend update isn't always wrong: the share did move, and something we don't follow can have happened. An answer names no cause either way.
- Each question without an update was asked 4 times, with as many pretend updates as a question of its kind has real ones, at least a week apart.
- A change that no update started, such as a sale's, is found only when the days asked about show it.
