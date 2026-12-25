"""The verdict check's marks (ADR-031): what the frozen dates must give, and the PR comment.

The marks are fixed numbers in evals/thresholds.yaml, not a comparison with main's last run: on a
date without an update every credit is wrong, whatever main does. The two that ask for credited
updates are there because rules that never credit anything would make no mistake at all.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from patchpulse.evals.bundle import THRESHOLDS_PATH
from patchpulse.evals.verdict_dates import NO_UPDATE, Group, Outcome

KEY = "verdict_dates"
CREDITS = ("established", "likely")
GROUP_NAMES: dict[Group, str] = {
    "update": "real updates",
    "quiet": "days without an update",
    "awards": "weeks around Steam Awards",
    "late": "days before a hidden update",
}
LISTED = 40  # wrong credits and failed dates named in the comment


@dataclass(frozen=True)
class Marks:
    wrong_established: Mapping[Group, int]  # at most, by group without an update
    wrong_likely: Mapping[Group, int]
    credited: int  # at least: real updates given either level
    established: int  # at least


@dataclass(frozen=True)
class MarkRow:
    mark: str
    label: str
    dates: int
    found: int
    limit: int
    at_least: bool

    @property
    def ok(self) -> bool:
        return self.found >= self.limit if self.at_least else self.found <= self.limit


@dataclass(frozen=True)
class MarkResult:
    rows: tuple[MarkRow, ...]
    wrong: tuple[Outcome, ...]  # an update blamed that wasn't there, or a date that failed

    @property
    def breaches(self) -> tuple[str, ...]:
        return tuple(row.mark for row in self.rows if not row.ok)

    @property
    def passed(self) -> bool:
        return not self.breaches


def read_marks(path: Path = THRESHOLDS_PATH) -> Marks | None:
    """None for a file from before the check; anything half written raises."""
    given = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get(KEY)
    if given is None:
        return None
    names = {f.name for f in fields(Marks)}
    if not isinstance(given, dict) or set(given) != names:
        raise ValueError(f"{path}: {KEY} must hold {', '.join(sorted(names))}")
    for name in ("wrong_established", "wrong_likely"):
        if not isinstance(given[name], dict) or set(given[name]) != set(NO_UPDATE):
            raise ValueError(f"{path}: {KEY}.{name} must hold {', '.join(NO_UPDATE)}")
    return Marks(**given)


def changed_marks(pr: Marks, main: Marks) -> tuple[str, ...]:
    return tuple(f.name for f in fields(Marks) if getattr(pr, f.name) != getattr(main, f.name))


def check(outcomes: Sequence[Outcome], marks: Marks) -> MarkResult:
    def among(group: Group, *levels: str) -> int:
        return sum(o.case.group == group and o.level in levels for o in outcomes)

    total = {group: sum(o.case.group == group for o in outcomes) for group in GROUP_NAMES}
    rows = [
        MarkRow(
            f"wrong_{level}.{group}",
            f"Wrongly {level}, {GROUP_NAMES[group]}",
            total[group],
            among(group, level),
            limits[group],
            at_least=False,
        )
        for level, limits in zip(
            CREDITS, (marks.wrong_established, marks.wrong_likely), strict=True
        )
        for group in NO_UPDATE
    ]
    updates = total["update"]
    rows += [
        MarkRow("credited", "Real updates credited", updates, among("update", *CREDITS),
                marks.credited, at_least=True),
        MarkRow("established", "Real updates established", updates, among("update", "established"),
                marks.established, at_least=True),
        MarkRow("no_verdict", "Dates without a verdict", len(outcomes),
                sum(o.level is None for o in outcomes), 0, at_least=False),
    ]  # fmt: skip
    wrong = [
        o for o in outcomes if o.level is None or (o.case.group in NO_UPDATE and o.level in CREDITS)
    ]
    return MarkResult(tuple(rows), tuple(wrong))


def render_verdict_comment(
    result: MarkResult,
    games: Mapping[int, str],
    *,
    commit: str,
    changed_marks: Sequence[str] = (),
    changed_dates: bool = False,
) -> str:
    """Numbers, games and dates only."""
    failed = len(result.breaches)
    verdict = f"failed ({failed} of {len(result.rows)} marks)" if failed else "passed"
    lines = [
        f"## Verdict check: {verdict}",
        "",
        "Every date goes through this PR's rules. On a day without an update, a verdict that "
        "credits one is wrong.",
        "",
        "| Check | Dates | Found | Allowed | |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {row.label} | {row.dates:,} | {row.found} | "
        f"{'at least' if row.at_least else 'at most'} {row.limit} | "
        f"{'pass' if row.ok else 'FAIL'} |"
        for row in result.rows
    ]
    if changed_marks:
        lines += ["", f"This PR changes the marks ({', '.join(changed_marks)}): main's apply until "
                  "it merges."]  # fmt: skip
    if changed_dates:
        lines += ["", "This PR changes the dates themselves (evals/dates/), so its numbers don't "
                  "compare with main's. Merge it only on purpose."]  # fmt: skip
    if result.wrong:
        worst = sorted(
            result.wrong,
            key=lambda o: (o.level is not None, o.level != "established", o.case.appid,
                           o.case.start),
        )  # fmt: skip
        lines += ["", "<details><summary>Wrong credits and failed dates</summary>", ""]
        lines += [
            f"- {games.get(o.case.appid, str(o.case.appid))}, {o.case.start.day} "
            f"{o.case.start:%B %Y} ({GROUP_NAMES[o.case.group]}): {o.level or o.error}"
            for o in worst[:LISTED]
        ]
        if len(worst) > LISTED:
            lines.append(f"\nand {len(worst) - LISTED} more in the run's file")
        lines += ["", "</details>"]
    lines += ["", f"This PR: commit {commit}. It catches rules that got worse; it doesn't prove "
              "them right, since these dates helped to choose them."]  # fmt: skip
    return "\n".join(lines) + "\n"
