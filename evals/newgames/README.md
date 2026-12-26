# Test on games the rules have never seen

The rules that name an update as the cause of a change were tuned on 15 games. This folder tests them on 32 others, once. **They failed:** the result is in [`reports/evals/new-games.md`](../../reports/evals/new-games.md). As decided before the test, they may not name an update on the site; a new rule has to pass on other games first.

| File | What it is |
|---|---|
| `games.yaml`, `updates.csv`, `events.csv`, `cases.csv` | The games, their updates, other events and the dates to judge |
| `marks.yaml` | What the rules had to reach, and what follows if they don't |
| `lock.sha256` | Fingerprints of the files above and of every rule, committed before any review was counted |
| `daily.parquet` | Reviews per day: counts only, no text |
| `levels.parquet` | The verdict on each date |
| `cause-reader.md`, `cause-list.csv`, `cause-answers.csv` | The check of the causes: instructions, dates without their verdict, answers |

## Good to know

- **The code** that chose the games, counted their reviews and judged the dates is at commit `8d8be1c`. It left with the rules it tested: reports name no cause any more.
- **Before the lock**, five best-sellers were left out because the project had already looked at their review totals, and eight because their posts were misread as updates.
- **After the lock**, the first download stopped on every machine before asking Steam for anything: a Python package was missing. The workflow was fixed. No locked file changed.
- **The causes** were read by an AI agent that didn't see the verdicts. A second AI look at its 15 links found the claim fully in 13 and partly in 2 (ids 11 and 18). No answer was changed, and no person checked them.

## What the two wrong causes were

Both changes were real and came from an update released the day before. Our list of updates had the wrong day:

- **S.T.A.L.K.E.R. 2, August 2026.** A post announcing update 2.0 six days early was taken for its release. The real release was then counted as part of it, and the drop went to the small patch of the next day.
- **Warhammer 40,000: Darktide, June 2024.** The big update's post, titled "OUT NOW!", was not read as an update. A developer blog the day after was.

They still count as wrong: a report would have named the wrong update.
