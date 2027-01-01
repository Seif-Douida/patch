"""`backfill-reports` with several Google keys: one worker a key on one list, without a database."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from threading import Barrier
from typing import Any

from backfill_fixtures import CHAIN, START, Scripted, four_reports
from fake_clock import FakeClock
from pydantic import SecretStr

from patchpulse.agent.cli import QUOTA_SPENT, BackfillOutcome, _live_deps, write_due
from patchpulse.agent.graph import AgentDeps
from patchpulse.agent.llm_cache import ReplayCache
from patchpulse.agent.report import Report
from patchpulse.agent.router import ModelRouter
from patchpulse.agent.store import reports_due
from patchpulse.config import LabSettings

BUNDLE = four_reports()
DUE = reports_due(BUNDLE, {})


class Together(Scripted):
    """Its first answer waits until the other keys' first requests have come too."""

    def __init__(self, barrier: Barrier, budget: int = 1_000) -> None:
        super().__init__(budget)
        self.barrier = barrier

    def generate(self, system: str, user: str, **given: Any) -> Any:
        if self.calls == 0:
            self.barrier.wait(timeout=10)
        return super().generate(system, user, **given)


def run(models: list[Scripted]) -> tuple[BackfillOutcome, list[tuple[str, int]], list[str]]:
    clock = FakeClock(START)
    workers = [
        AgentDeps(
            bundle=BUNDLE,
            router=ModelRouter(
                CHAIN,
                dict.fromkeys(CHAIN, model),
                ReplayCache(Path("unused.sqlite"), "live"),
                clock=clock,
            ),
        )
        for model in models
    ]
    written: list[tuple[str, int]] = []
    lines: list[str] = []

    def write(bundle_id: str, horizon: int, report: Report) -> bool:
        assert not report.basic
        written.append((bundle_id, horizon))
        return True

    outcome = write_due(DUE, workers, write, out=lines.append, every=2, sleep=clock.sleep)
    return outcome, written, lines


def test_the_keys_share_the_list_and_write_each_report_once() -> None:
    barrier = Barrier(2)
    models: list[Scripted] = [Together(barrier), Together(barrier)]

    outcome, written, lines = run(models)

    assert outcome == BackfillOutcome(due=4, written=4, skipped=0, stopped=None)
    assert sorted(written) == sorted(DUE)
    assert all(m.calls > 0 for m in models)  # both worked, at the same time
    assert lines == ["2 of 4 reports done"]


def test_a_spent_key_leaves_its_report_to_the_others() -> None:
    barrier = Barrier(2)
    spent = Together(barrier, budget=1)  # its draft finds the day's requests used up

    outcome, written, _ = run([spent, Together(barrier)])

    assert outcome == BackfillOutcome(due=4, written=4, skipped=0, stopped=None)
    assert sorted(written) == sorted(DUE)


def test_every_key_spent_stops_the_run_and_counts_what_is_left() -> None:
    barrier = Barrier(2)

    outcome, written, _ = run([Together(barrier, budget=3), Together(barrier, budget=3)])

    assert outcome == BackfillOutcome(due=4, written=2, skipped=0, stopped=QUOTA_SPENT)
    assert len(set(written)) == 2


def test_the_last_report_using_up_the_quota_is_a_finished_run() -> None:
    outcome, _, _ = run([Scripted(budget=2 * len(DUE))])

    assert outcome == BackfillOutcome(due=4, written=4, skipped=0, stopped=None)


def test_each_key_in_env_is_a_worker_with_its_own_count(tmp_path: Path) -> None:
    keys: dict[str, Any] = {
        "gemini_api_key": SecretStr("hunter2-a"),
        "KEY_PROJECT1": SecretStr("hunter2-b"),
        "KEY_PROJECT2": SecretStr("hunter2-a"),  # the first key again: one project, one worker
        "data_dir": tmp_path,
    }
    with ExitStack() as stack:
        workers = _live_deps(stack, LabSettings(**keys), tmp_path / "none")(BUNDLE)

    clients: list[Any] = [w.router.clients[CHAIN[0]] for w in workers]
    assert [c.limiter.state_path.name for c in clients] == [
        "gemini_usage.json",
        "gemini_usage_project1.json",
    ]
    assert workers[0].steam is workers[1].steam  # one pace for Steam
