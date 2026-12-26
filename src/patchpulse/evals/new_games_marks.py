"""The test on new games: its marks, what follows from them, and the report.

`evals/newgames/marks.yaml` was written before the counts were downloaded. Everything here reads
the levels table (`levels_table`), one row a date, so the report can be made again from the
committed file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from math import inf, isinf
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from patchpulse.agent.gate import CLEAR_PTS
from patchpulse.evals.new_games import FOLDER, SEED
from patchpulse.evals.verdict_dates import Outcome

NAMED = ("established", "likely")
ANSWERS = ("update", "other", "both", "cant_tell")
KINDS = (("update",), ("quiet", "awards"), ("late",))
RESAMPLES = 2_000


@dataclass(frozen=True)
class NewMarks:
    wrong_at_most: float
    ratio_at_least: float
    late_at_most: float
    cause_at_least: float
    ratio_floor: float
    named_at_least: int
    judged_at_least: int
    reviews_a_day: int


@dataclass(frozen=True)
class Ratio:
    """How much more often a real update is named than a pretend one of the same game."""

    ratio: float  # infinite when no pretend one is
    low: float  # the 90% range, from game-months drawn again and again
    high: float


@dataclass(frozen=True)
class MarkFound:
    mark: str
    label: str
    found: str
    limit: str
    value: float
    ok: bool


@dataclass(frozen=True)
class Cause:
    """Mark 4, over the updates the report named."""

    judged: int
    right: int
    untold: int  # the public record doesn't say


@dataclass(frozen=True)
class HiddenList:
    reader: pd.DataFrame  # what the reader gets
    key: pd.DataFrame


def read_new_marks(path: Path = FOLDER / "marks.yaml") -> NewMarks:
    given = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = {f.name for f in fields(NewMarks)}
    if not isinstance(given, dict) or set(given) != names:
        raise ValueError(f"{path} must hold {', '.join(sorted(names))}")
    return NewMarks(**given)


def levels_table(outcomes: Sequence[Outcome]) -> pd.DataFrame:
    rows = []
    for o in outcomes:
        said = o.verdict
        rows.append(
            {
                "group": o.case.group,
                "appid": o.case.appid,
                "start": o.case.start.isoformat(),
                "hides": o.case.hides.isoformat() if o.case.hides else "",
                "level": o.level or "",
                "before": None if said is None else said.before,
                "after": None if said is None else said.after,
                "old_rule": bool(o.old_rule),
                "doubts": "" if said is None else ";".join(dict.fromkeys(said.doubts + said.named)),
                "error": o.error or "",
            }
        )
    return pd.DataFrame(rows).astype({"before": "Int64", "after": "Int64"})


def named(levels: pd.DataFrame) -> pd.Series[bool]:
    return levels["level"].isin(NAMED)


def _of(levels: pd.DataFrame, *groups: str) -> pd.DataFrame:
    return levels[levels["group"].isin(groups)]


def better_than_chance(levels: pd.DataFrame, by: pd.Series[bool] | None = None) -> Ratio:
    """`by`: which dates count as named (default: the verdict's). Dates of a month move together,
    so whole months of a game are drawn again, not dates."""
    hit = named(levels) if by is None else by
    table = levels.assign(hit=hit.astype(float), month=levels["start"].str[:7])
    rng = np.random.default_rng(SEED)
    found = np.zeros(1 + RESAMPLES)  # the first as counted, the others resampled
    expected = np.zeros(1 + RESAMPLES)
    for _, game in table.groupby("appid"):
        real, pretend = _months(game, "update"), _months(game, "quiet")
        if len(real) == 0 or len(pretend) == 0:
            continue
        real_hits, real_dates = _again(rng, real)
        quiet_hits, quiet_dates = _again(rng, pretend)
        found += real_hits
        expected += real_dates * quiet_hits / quiet_dates
    ratios = np.divide(found, expected, out=np.full_like(found, inf), where=expected > 0)
    ratios[(expected == 0) & (found == 0)] = 0.0
    # Not interpolated: between a number and infinity there is no middle.
    low = np.quantile(ratios[1:], 0.05, method="lower")
    high = np.quantile(ratios[1:], 0.95, method="higher")
    return Ratio(float(ratios[0]), float(low), float(high))


def _months(game: pd.DataFrame, group: str) -> np.ndarray:
    """(dates named, dates) of each month."""
    months = _of(game, group).groupby("month")["hit"].agg(["sum", "count"])
    return months.to_numpy(dtype=float)


def _again(rng: np.random.Generator, months: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    drawn = months[rng.integers(0, len(months), (RESAMPLES, len(months)))].sum(axis=1)
    both = np.vstack([months.sum(axis=0), drawn])
    return both[:, 0], both[:, 1]


def judge(levels: pd.DataFrame, marks: NewMarks) -> tuple[MarkFound, ...]:
    """Marks 1 to 3. A date that broke counts as wrong."""
    without, late = _of(levels, "quiet", "awards"), _of(levels, "late")
    chance = better_than_chance(levels)

    def share(mark: str, label: str, dates: pd.DataFrame, limit: float) -> MarkFound:
        bad = int((named(dates) | (dates["level"] == "")).sum())
        value = bad / len(dates)
        return MarkFound(mark, label, f"{bad} of {len(dates):,}", f"at most {limit:.0%}", value,
                         value <= limit)  # fmt: skip

    return (
        share("wrong", "Named an update when there was none", without, marks.wrong_at_most),
        MarkFound(
            "ratio",
            "Named real updates more often than pretend ones",
            f"{_times(chance.ratio)} (90% range {_times(chance.low)} to {_times(chance.high)})",
            f"low end at least {marks.ratio_at_least:g} times",
            chance.low,
            chance.low >= marks.ratio_at_least,
        ),
        share("late", "Named days before the update that caused the change", late,
              marks.late_at_most),
        MarkFound(
            "named",
            "Real updates named",
            f"{int(named(_of(levels, 'update')).sum())} of {len(_of(levels, 'update'))}",
            f"at least {marks.named_at_least} to say anything",
            float(named(_of(levels, "update")).sum()),
            int(named(_of(levels, "update")).sum()) >= marks.named_at_least,
        ),
    )  # fmt: skip


def _times(value: float) -> str:
    return "no limit" if isinf(value) else f"{value:.1f}"


CONSEQUENCES = {
    "no_names": "No update is named on the site. Such reports say \"clear change, cause unknown\" "
    "until a new rule passes on other games it has never seen.",
    "not_shown": "Too few updates were named to say anything. Nothing is claimed from this test.",
    "as_built": "The verdicts go live as built.",
    "more_than_chance": "The verdicts go live, and the site says \"more often than chance\" "
    "instead of \"about 8 in 10\".",
    "timing_only": "\"Likely the update\" becomes \"started with the update\": the timing is "
    "shown, the cause isn't.",
    "cause_unsettled": "The public record settles too few causes: the site claims nothing about "
    "how often the cause is right.",
    "cause_unread": "The cause was not read yet: nothing goes live before it is.",
}  # fmt: skip


def consequences(
    found: Sequence[MarkFound], read: Cause | None, marks: NewMarks
) -> tuple[str, ...]:
    """Codes of CONSEQUENCES, in the order marks.yaml gives."""
    by = {row.mark: row for row in found}
    if not by["wrong"].ok or not by["late"].ok:
        return ("no_names",)
    if not by["named"].ok:
        return ("not_shown",)
    if by["ratio"].value < marks.ratio_floor:
        return ("no_names",)
    if read is None:
        return ("cause_unread",)
    follow = [] if by["ratio"].ok else ["more_than_chance"]
    if read.judged < marks.judged_at_least:
        follow.append("cause_unsettled")
    elif read.right / read.judged < marks.cause_at_least:
        follow.append("timing_only")
    return tuple(follow) or ("as_built",)


# Mark 4.


def hidden_list(levels: pd.DataFrame, names: Mapping[int, str]) -> HiddenList:
    """Every update named, and as many clear changes at an update that wasn't, in random order. The
    same table gives the same list, so the key needs no file."""
    rng = np.random.default_rng(SEED)
    updates = _of(levels, "update")
    yes = updates[named(updates)]
    clear = updates[updates["level"] == "clear"]
    no = clear.iloc[np.sort(rng.permutation(len(clear))[: len(yes)])]
    both = pd.concat([yes, no])
    both = both.iloc[rng.permutation(len(both))]
    key = pd.DataFrame(
        {
            "id": range(1, len(both) + 1),
            "appid": both["appid"].to_numpy(),
            "start": both["start"].to_numpy(),
            "level": both["level"].to_numpy(),
            "named": named(both).to_numpy(),
            "doubts": both["doubts"].to_numpy(),
        }
    )
    reader = pd.DataFrame(
        {
            "id": key["id"],
            "game": [names[int(a)] for a in key["appid"]],
            "date": key["start"],
            "before": both["before"].to_numpy(),
            "after": both["after"].to_numpy(),
        }
    )
    return HiddenList(reader, key)


def cause(key: pd.DataFrame, answers: pd.DataFrame, *, of_named: bool = True) -> Cause:
    """`both` is right only when the report names the other thing too. `of_named=False`: the clear
    changes where no update was named, to compare with."""
    unknown = set(answers["answer"]) - set(ANSWERS)
    if unknown:
        raise ValueError(f"unknown answers: {', '.join(sorted(unknown))}")
    joined = key.merge(answers, on="id", how="left")
    missing = joined[joined["answer"].isna()]["id"].tolist()
    if missing:
        raise ValueError(f"no answer for {', '.join(map(str, missing))}")
    asked = joined[joined["named"] == of_named]
    judged = asked[asked["answer"] != "cant_tell"]
    right = [
        r.answer == "update" or (r.answer == "both" and str(r.other) in str(r.doubts).split(";"))
        for r in judged.itertuples()
    ]
    return Cause(len(judged), sum(right), len(asked) - len(judged))


# The report.


def moved(levels: pd.DataFrame) -> pd.Series[bool]:
    """The simplest rule: the share moved by the points we call clear, so blame the update."""
    return ((levels["after"] - levels["before"]).abs() >= CLEAR_PTS).fillna(False).astype(bool)


def render_report(
    levels: pd.DataFrame,
    marks: NewMarks,
    names: Mapping[int, str],
    *,
    read: Cause | None,
    dropped: Sequence[str],
    changed: Sequence[str],
    others: Cause | None = None,
) -> str:
    found = judge(levels, marks)
    updates = _of(levels, "update")
    lines = [
        "# The verdict rules on games they have never seen",
        "",
        f"{levels['appid'].nunique()} games, {len(updates)} updates and "
        f"{len(levels) - len(updates):,} dates without one, read once. The games, the dates, the "
        "rules and the marks were committed before any review was counted "
        f"(`{FOLDER.as_posix()}/`).",
        "",
        "| | Found | To pass | |",
        "|---|---|---|---|",
        *(
            f"| {row.label} | {row.found} | {row.limit} | {'Passed' if row.ok else 'Failed'} |"
            for row in found
        ),
    ]
    label = "The update was really the cause, by the public record"
    limit = f"at least {marks.cause_at_least:.0%} of {marks.judged_at_least} or more"
    if read is None:
        lines.append(f"| {label} | not read yet | {limit} | |")
    else:
        ok = read.judged >= marks.judged_at_least and (
            read.right / read.judged >= marks.cause_at_least
        )
        lines.append(
            f"| {label} | {read.right} of {read.judged} ({read.untold} can't be told) | {limit} | "
            f"{'Passed' if ok else 'Failed'} |"
        )
    lines += ["", "**What follows, as decided before:**", ""]
    lines += [f"- {CONSEQUENCES[code]}" for code in consequences(found, read, marks)]
    if others is not None and others.judged:
        lines += [
            "",
            f"Of the clear changes where no update was named, the record blames the update in "
            f"{others.right} of {others.judged} ({others.untold} can't be told).",
        ]
    lines += ["", "## Beside simpler rules", "", "Shown to compare, not a mark.", ""]
    lines += _rules(levels)
    lines += ["", "## Game by game", "", *_games(levels, names)]
    if read is not None:  # before that, the list would tell the reader what they are asked
        lines += ["", "## Every update it named", "", *_list(levels, names)]
    lines += ["", "## What to know", ""]
    lines += [
        '- Only reviews per day were counted: "established" and "likely" can\'t be told apart '
        "here, and a discount can't be ruled out.",
        "- These are best-sellers. A smaller game may behave differently.",
        "- Dates of the same month move together, so the range draws whole months again.",
    ]
    if read is not None:
        lines.append("- The causes were read by an AI agent that didn't see the verdicts. No "
                     "person checked them.")  # fmt: skip
    if dropped:
        lines.append(f"- Left out, with under {marks.reviews_a_day} reviews on a median day: "
                     f"{', '.join(dropped)}.")  # fmt: skip
    broken = int((levels["level"] == "").sum())
    if broken:
        lines.append(f"- {broken} dates gave no verdict because of an error, and count as wrong.")
    if changed:
        lines.append("- Changed since the lock, to make the test run: "
                     f"{', '.join(f'`{name}`' for name in changed)}. No rule changed.")  # fmt: skip
    return "\n".join(lines) + "\n"


def _rules(levels: pd.DataFrame) -> list[str]:
    rows = [
        "| Rule | Updates named | Wrong, of dates without one | Late | Times more than chance |",
        "|---|---|---|---|---|",
    ]
    for name, by in (
        ("The verdict", named(levels)),
        (
            "The estimate alone, without a look at the change itself",
            levels["old_rule"].astype(bool),
        ),
        (f"The share moved {CLEAR_PTS} points, so blame the update", moved(levels)),
    ):
        cells = [
            f"{int(by[dates.index].sum())} of {len(dates):,}"
            for dates in (_of(levels, *groups) for groups in KINDS)
        ]
        chance = better_than_chance(levels, by)
        rows.append(
            f"| {name} | {' | '.join(cells)} | {_times(chance.ratio)} "
            f"({_times(chance.low)} to {_times(chance.high)}) |"
        )
    return rows


def _list(levels: pd.DataFrame, names: Mapping[int, str]) -> list[str]:
    """The wrong ones first."""
    hits = levels[named(levels)].sort_values(["appid", "start"])
    real = hits["group"] == "update"
    rows = ["| Game | Date | Positive before | After | |", "|---|---|---|---|---|"]
    for wrong, part in ((True, hits[~real]), (False, hits[real])):
        rows += [
            f"| {names[int(str(r.appid))]} | {r.start} | {r.before}% | {r.after}% | "
            f"{'wrong: no update that day' if wrong else ''} |"
            for r in part.itertuples()
        ]
    return rows


def _games(levels: pd.DataFrame, names: Mapping[int, str]) -> list[str]:
    rows = ["| Game | Updates | Named | Dates without one | Wrong |", "|---|---|---|---|---|"]
    for appid, game in levels.groupby("appid"):
        real, rest = _of(game, "update"), _of(game, "quiet", "awards", "late")
        rows.append(
            f"| {names[int(str(appid))]} | {len(real)} | {int(named(real).sum())} | {len(rest)} | "
            f"{int(named(rest).sum())} |"
        )
    return rows
