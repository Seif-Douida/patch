"""The verdict check's marks (ADR-031): what the frozen dates must give, and the PR comment.

The marks are fixed numbers in evals/thresholds.yaml, not a comparison with main's last run. A clear
change on a date without an update can be real, but it must stay rare: the line is what the game
does in its quiet weeks. The mark on real updates is there because rules that never call a change
clear would pass all the others.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from patchpulse.agent.verdict import CLEAR_LEVELS
from patchpulse.evals.bundle import THRESHOLDS_PATH
from patchpulse.evals.verdict_dates import NO_UPDATE, Group, Outcome

KEY = "verdict_dates"
GROUP_NAMES: dict[Group, str] = {
    "update": "real updates",
    "quiet": "days without an update",
    "awards": "weeks around Steam Awards",
    "late": "days before a hidden update",
}
LISTED = 40  # failed dates named in the comment


@dataclass(frozen=True)
class Marks:
    clear: Mapping[Group, int]  # clear changes, at most, by group without an update
    clear_updates: int  # at least, around real updates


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
    failed: tuple[Outcome, ...]  # dates without a verdict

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
    if not isinstance(given["clear"], dict) or set(given["clear"]) != set(NO_UPDATE):
        raise ValueError(f"{path}: {KEY}.clear must hold {', '.join(NO_UPDATE)}")
    return Marks(**given)


def changed_marks(pr: Marks, main: Marks) -> tuple[str, ...]:
    return tuple(f.name for f in fields(Marks) if getattr(pr, f.name) != getattr(main, f.name))


def check(outcomes: Sequence[Outcome], marks: Marks) -> MarkResult:
    total = {group: sum(o.case.group == group for o in outcomes) for group in GROUP_NAMES}
    clear = {
        group: sum(o.case.group == group and o.level in CLEAR_LEVELS for o in outcomes)
        for group in GROUP_NAMES
    }
    failed = tuple(o for o in outcomes if o.level is None)
    rows = [
        MarkRow(
            f"clear.{group}",
            f"Clear change, {GROUP_NAMES[group]}",
            total[group],
            clear[group],
            marks.clear[group],
            at_least=False,
        )
        for group in NO_UPDATE
    ]
    rows += [
        MarkRow("clear_updates", f"Clear change, {GROUP_NAMES['update']}", total["update"],
                clear["update"], marks.clear_updates, at_least=True),
        MarkRow("no_verdict", "Dates without a verdict", len(outcomes), len(failed), 0,
                at_least=False),
    ]  # fmt: skip
    return MarkResult(tuple(rows), failed)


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
        "Every date goes through this PR's rules. On a day without an update, a clear change "
        "should be rare.",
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
    if result.failed:
        lines += ["", "<details><summary>Dates without a verdict</summary>", ""]
        lines += [
            f"- {games.get(o.case.appid, str(o.case.appid))}, {o.case.start.day} "
            f"{o.case.start:%B %Y} ({GROUP_NAMES[o.case.group]}): {o.error}"
            for o in result.failed[:LISTED]
        ]
        if len(result.failed) > LISTED:
            lines.append(f"\nand {len(result.failed) - LISTED} more in the run's file")
        lines += ["", "</details>"]
    lines += ["", f"This PR: commit {commit}. It catches rules that got worse; it doesn't prove "
              "them right, since these dates helped to choose them."]  # fmt: skip
    return "\n".join(lines) + "\n"
