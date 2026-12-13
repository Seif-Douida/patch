"""Phase 7 Task 7: the online evals of the night's reports (design D4)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any

import pytest
from eval_fixtures import aspects_call, claim, hypotheses
from eval_fixtures import report as make_report
from sqlalchemy import Engine

from patchpulse.agent.graph import RunRecord
from patchpulse.agent.llm_cache import ReplayCache
from patchpulse.agent.report import Claim, EvidenceRef, WithheldClaim
from patchpulse.agent.router import AllModelsDownError, ModelRouter
from patchpulse.agent.tools import Trace
from patchpulse.evals.decision_judge import DecisionJudge
from patchpulse.evals.judge import JudgeItem, JudgeRun, RouterJudge, judge_chain, online_judge_chain
from patchpulse.labeling.decisions import DecisionAnswer, DecisionUnavailableError
from patchpulse.labeling.llm import LLMResponse
from patchpulse.labeling.teachers import TeacherModels, load_model_config
from patchpulse.monitoring.alerts import load_rules
from patchpulse.monitoring.store import MetricRow, read_metrics, write_metrics
from patchpulse.pipeline.online_eval import (
    langfuse_outcome,
    online_judge,
    report_metrics,
    run_online_evals,
    verifier_outcome,
)
from patchpulse.pipeline.reports import ScoredRun

SENTINEL_CLAIM = "SENTINEL-CLAIM players say the servers melted after the patch"
SENTINEL_REVIEW = "SENTINEL-REVIEW the servers melted and the devs went silent for days"
TODAY = date(2026, 11, 23)


def quoting(claim_id: str, *review_ids: int) -> Claim:
    return claim(claim_id, SENTINEL_CLAIM).model_copy(update={"review_ids": list(review_ids)})


def figure(claim_id: str) -> Claim:
    return claim(claim_id, "Policy complaints rose 2 points.").model_copy(
        update={
            "value": 2.0,
            "unit": "pp",
            "evidence": EvidenceRef(
                call_id="r.1", json_path="aspects.platform_policy.negative.change"
            ),
        }
    )


def scored_run(report_id: str = "p1-7d", trace_id: str | None = "t1") -> ScoredRun:
    withheld = (WithheldClaim(claim=claim("c3", "Sales doubled."), rule="V2"),)
    result = make_report(
        hypotheses(("H1",)), claims=(quoting("c1", 101), figure("c2")), withheld=withheld
    )
    result = result.model_copy(update={"report_id": report_id})
    trace = Trace(calls=[aspects_call(2.0, 1.0)], retrieved={101: SENTINEL_REVIEW})
    record = RunRecord(result, None, result.hypotheses, None, None, trace, False, trace_id)
    return ScoredRun(report_id, record, trace_id)


def now() -> datetime:
    return datetime(2026, 11, 23, 3, tzinfo=UTC)


class FakeJudge:
    def __init__(self, supported: bool = True, *, down: bool = False) -> None:
        self.supported = supported
        self.down = down
        self.calls = 0

    def generate(
        self, system: str, user: str, *, json_schema: Mapping[str, Any] | None, **_: Any
    ) -> LLMResponse:
        self.calls += 1
        if self.down:
            raise AllModelsDownError("no model answered")
        return LLMResponse(
            json.dumps({"supported": self.supported, "reason": "r"}), 100, 10, "STOP"
        )


def router(judge: FakeJudge, tmp_path: Any) -> ModelRouter:
    return ModelRouter(
        ["judge"], {"judge": judge}, ReplayCache(tmp_path / "c.sqlite", "live"), clock=now
    )


class Scores:
    def __init__(self) -> None:
        self.sent: list[tuple[str | None, str, float]] = []

    def start(self, *_: Any, **__: Any) -> Any:
        raise AssertionError("the online evals never start a trace")

    def score(self, trace_id: str | None, name: str, value: float) -> None:
        self.sent.append((trace_id, name, value))

    def close(self) -> None:
        return None


def test_report_metrics_count_the_verifier_and_the_judge() -> None:
    rows = {r.metric: r for r in report_metrics(scored_run(), {"online/p1-7d/c1/r101": False})}

    assert rows["pre_verifier_pass_rate"].value == pytest.approx(2 / 3)
    assert rows["pre_verifier_pass_rate"].n == 3
    assert rows["withheld.V2"].value == 1
    assert rows["reworded"].value == 0
    assert rows["judge.citation_support"].value == pytest.approx(0.0)
    assert all(r.family == "online" and r.scope == "report:p1-7d" for r in rows.values())


@pytest.mark.integration
def test_verifier_numbers_are_stored_even_when_the_judge_is_down(
    migrated_engine: Engine, tmp_path: Any
) -> None:
    outcome = run_online_evals(
        migrated_engine, [scored_run()], judge=RouterJudge(router(FakeJudge(down=True), tmp_path)),
        tracer=Scores(), run_id=5, today=TODAY, deadline=float("inf"), clock=lambda: 0.0,
    )  # fmt: skip

    assert outcome.reports == 1
    assert outcome.judged_items == 0
    from patchpulse.monitoring.store import read_metrics

    with migrated_engine.connect() as connection:
        rows = {r.metric for r in read_metrics(connection, family="online", scope="report:p1-7d")}
    assert "pre_verifier_pass_rate" in rows
    assert "judge.citation_support" not in rows


@pytest.mark.integration
def test_scores_reach_the_reports_trace_and_names_say_judge(
    migrated_engine: Engine, tmp_path: Any
) -> None:
    tracer = Scores()
    run_online_evals(
        migrated_engine, [scored_run(trace_id="t9")],
        judge=RouterJudge(router(FakeJudge(), tmp_path)),
        tracer=tracer, run_id=5, today=TODAY, deadline=float("inf"), clock=lambda: 0.0,
    )  # fmt: skip

    names = {name for trace_id, name, _ in tracer.sent if trace_id == "t9"}
    assert "online.pre_verifier_pass_rate" in names
    assert "online.judge.citation_support" in names
    assert all(trace_id == "t9" for trace_id, _, _ in tracer.sent)


@pytest.mark.integration
def test_online_metrics_hold_no_text(migrated_engine: Engine, tmp_path: Any) -> None:
    tracer = Scores()
    run_online_evals(
        migrated_engine, [scored_run()], judge=RouterJudge(router(FakeJudge(), tmp_path)),
        tracer=tracer, run_id=5, today=TODAY, deadline=float("inf"), clock=lambda: 0.0,
    )  # fmt: skip

    from sqlalchemy import text

    with migrated_engine.connect() as connection:
        stored = connection.execute(text("SELECT * FROM ops.eval_metric")).all()
    everything = " ".join(str(v) for row in stored for v in row) + " ".join(map(str, tracer.sent))
    assert "SENTINEL" not in everything


def report_row(rid: int, rate: float, drafted: int = 10) -> MetricRow:
    return MetricRow(
        "online",
        "pre_verifier_pass_rate",
        f"report:r{rid}",
        TODAY,
        TODAY,
        rate,
        None,
        None,
        drafted,
    )


@pytest.mark.integration
def test_the_verifier_alert_needs_ten_reports_and_breaches_below_eighty_percent(
    migrated_engine: Engine,
) -> None:
    rule = load_rules()["verifier_dropped"]
    with migrated_engine.begin() as connection:
        write_metrics(connection, [report_row(i, 0.7) for i in range(9)], run_id=1)
        assert verifier_outcome(connection, rule).breached is None
        write_metrics(connection, [report_row(9, 0.7)], run_id=2)
        assert verifier_outcome(connection, rule).breached is True
        write_metrics(connection, [report_row(i, 0.95) for i in range(10, 20)], run_id=3)
        assert verifier_outcome(connection, rule).breached is False


def test_langfuse_units_breach_at_forty_thousand() -> None:
    rule = load_rules()["langfuse_units"]
    assert langfuse_outcome(39_999, rule).breached is False
    assert langfuse_outcome(40_000, rule).breached is True
    assert langfuse_outcome(None, rule).breached is None


def test_the_judge_never_raises_an_alert() -> None:
    rules = load_rules()
    judged = [r for r in rules.values() if "judge" in r.id or "judge" in r.title.lower()]
    assert judged == []


class StallingJudge(FakeJudge):
    """Answers, but each answer takes `seconds` on its own clock (Gemma accepting and stalling)."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.now = 0.0
        self.seconds = seconds

    def generate(self, system: str, user: str, **kwargs: Any) -> LLMResponse:
        self.now += self.seconds
        return super().generate(system, user, **kwargs)


@pytest.mark.integration
def test_a_stalled_judge_stops_at_the_deadline(migrated_engine: Engine, tmp_path: Any) -> None:
    # Final review C1 (18 Nov): the deadline was checked only before each report, so a stalled
    # judge spent every item of a report past it.
    judge = StallingJudge(seconds=100.0)

    outcome = run_online_evals(
        migrated_engine, [scored_run(), scored_run("p2-7d")],
        judge=RouterJudge(router(judge, tmp_path)),
        tracer=Scores(), run_id=5, today=TODAY, deadline=50.0, clock=lambda: judge.now,
    )  # fmt: skip

    assert judge.calls == 1
    assert outcome.reports == 2  # the verifier's numbers still count for both


def test_the_online_judge_never_retries_a_stalled_request(tmp_path: Any) -> None:
    from pydantic import SecretStr

    from patchpulse.config import Settings
    from patchpulse.pipeline.online_eval import online_judge_router

    settings = Settings.model_construct(gemini_api_key=SecretStr("k-test"))
    judge = online_judge_router(
        settings, None, state_path=tmp_path / "s.json", cache_path=tmp_path / "c.sqlite",  # type: ignore[arg-type]
        clock=now,
    )  # fmt: skip

    (client,) = judge.clients.values()
    assert client.retry_errors is False  # type: ignore[attr-defined]


def test_the_online_judge_asks_the_server_first_then_google(tmp_path: Any) -> None:
    # Seif, 19 Nov: Google's Gemma judged 0 items that night (503s); the friend's server first.
    from pydantic import SecretStr

    from patchpulse.config import Settings
    from patchpulse.pipeline.online_eval import online_judge_router
    from patchpulse.pipeline.spotcheck import SERVER_TIMEOUT

    settings = Settings.model_construct(
        gemini_api_key=SecretStr("k-test"),
        llm_server_url="https://llm.example.net/v1",
        llm_server_key=SecretStr("s-test"),
    )
    judge = online_judge_router(
        settings, None, state_path=tmp_path / "s.json", cache_path=tmp_path / "c.sqlite",  # type: ignore[arg-type]
        clock=now,
    )  # fmt: skip

    assert judge.chain == ["selfhosted-gemma-4-31b", "gemma-4-31b"]
    server = judge.clients["selfhosted-gemma-4-31b"]
    assert server.max_attempts == 1  # type: ignore[attr-defined]  # the breaker moves on to Google
    assert server.timeout == SERVER_TIMEOUT  # type: ignore[attr-defined]


def test_the_online_judge_needs_one_of_its_models(tmp_path: Any) -> None:
    from patchpulse.config import Settings
    from patchpulse.pipeline.online_eval import online_judge_router

    with pytest.raises(ValueError, match=r"PP_LLM_SERVER_URL.*PP_GEMINI_API_KEY"):
        online_judge_router(
            Settings.model_construct(), None, state_path=tmp_path / "s.json",  # type: ignore[arg-type]
            cache_path=tmp_path / "c.sqlite", clock=now,
        )  # fmt: skip


class FakeDecider:
    """Says every item is supported."""

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.calls += 1
        return DecisionAnswer({key: 0.9 for key in questions}, input_tokens=400)


class OutageJudge:
    model_id = "gemini-decision-1"

    def __call__(self, items: Any, *, stop: Any = None) -> JudgeRun:
        raise DecisionUnavailableError(503, "overloaded")


def decision_settings() -> Any:
    from pydantic import SecretStr

    from patchpulse.config import Settings

    return Settings.model_construct(
        gemini_api_key=SecretStr("k-test"),
        llm_server_url="https://llm.example.net/v1",
        llm_server_key=SecretStr("s-test"),
    )


def gemma_models() -> TeacherModels:
    """The repo's models without `online_judge`: the nightly judge is Gemma's chain."""
    return load_model_config().model_copy(update={"online_judge": None})


def test_online_judge_key_leaves_the_phase6_judge_alone() -> None:
    """The CI eval gate replays Gemma's verdicts through `judge_chain` (evals/smoke.py): the
    nightly judge's own key must not move it."""
    models = load_model_config()

    assert judge_chain(models) == ["selfhosted-gemma-4-31b", "gemma-4-31b"]
    assert online_judge_chain(models) == ["gemini-decision-1"]
    assert online_judge_chain(gemma_models()) == judge_chain(models)


def test_online_judge_builds_decision_judge(tmp_path: Any) -> None:
    from patchpulse.labeling.decisions import DecisionClient

    judge = online_judge(
        decision_settings(), None, state_path=tmp_path / "s.json", cache_path=tmp_path / "c.sqlite",  # type: ignore[arg-type]
        clock=now,
    )  # fmt: skip

    assert isinstance(judge, DecisionJudge)
    assert judge.model_id == "gemini-decision-1"
    assert isinstance(judge.decider, DecisionClient)
    assert judge.decider.max_attempts == 2
    assert judge.decider.retry_errors is False


def test_online_judge_without_its_key_is_the_gemma_router(tmp_path: Any) -> None:
    judge = online_judge(
        decision_settings(), None, state_path=tmp_path / "s.json", cache_path=tmp_path / "c.sqlite",  # type: ignore[arg-type]
        clock=now, models=gemma_models(),
    )  # fmt: skip

    assert isinstance(judge, RouterJudge)
    assert judge.model_id == "gemma-4-31b"
    assert judge.router.chain == ["selfhosted-gemma-4-31b", "gemma-4-31b"]


@pytest.mark.integration
def test_judge_model_row_written_when_items_judged(migrated_engine: Engine) -> None:
    decider = FakeDecider()

    outcome = run_online_evals(
        migrated_engine, [scored_run()], judge=DecisionJudge(decider),
        tracer=Scores(), run_id=5, today=TODAY, deadline=float("inf"), clock=lambda: 0.0,
    )  # fmt: skip

    assert outcome.judged_items == decider.calls > 0
    with migrated_engine.connect() as connection:
        rows = [
            r
            for r in read_metrics(connection, family="online", scope="night")
            if r.metric.startswith("judge_model.")
        ]
    assert [(r.metric, r.value, r.n) for r in rows] == [
        ("judge_model.gemini-decision-1", None, outcome.judged_items)
    ]


@pytest.mark.integration
def test_no_judge_model_row_when_nothing_was_judged(migrated_engine: Engine) -> None:
    outcome = run_online_evals(
        migrated_engine, [scored_run()], judge=DecisionJudge(FakeDecider()),
        tracer=Scores(), run_id=5, today=TODAY, deadline=0.0, clock=lambda: 0.0,
    )  # fmt: skip

    assert outcome.judged_items == 0
    with migrated_engine.connect() as connection:
        metrics = {r.metric for r in read_metrics(connection, family="online", scope="night")}
    assert not any(metric.startswith("judge_model.") for metric in metrics)


@pytest.mark.integration
def test_decision_outage_keeps_verifier_numbers(migrated_engine: Engine) -> None:
    outcome = run_online_evals(
        migrated_engine, [scored_run()], judge=OutageJudge(),
        tracer=Scores(), run_id=5, today=TODAY, deadline=float("inf"), clock=lambda: 0.0,
    )  # fmt: skip

    assert outcome.judge_failed is True
    assert outcome.judged_items == 0
    with migrated_engine.connect() as connection:
        rows = {r.metric for r in read_metrics(connection, family="online", scope="report:p1-7d")}
    assert "pre_verifier_pass_rate" in rows


def test_router_judge_passes_the_items_to_the_router(tmp_path: Any) -> None:
    fake = FakeJudge()
    item = JudgeItem("i1", "citation", "A claim.", "Some evidence.", shipped=True)

    run = RouterJudge(router(fake, tmp_path))([item])

    assert run.verdicts == {"i1": True}
    assert fake.calls == 1
