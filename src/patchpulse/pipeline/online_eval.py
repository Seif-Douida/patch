"""Online evals of the night's reports (Phase 7 design D4, spec §14 "Online agent evals").

Every report the night wrote is scored: the verifier's numbers from the report itself (the share
of drafted claims that shipped, withheld claims by rule, rewordings), and the Phase 6 judge's two
questions on its shipped claims (citation support, figure faithfulness). The judge is Gemini
Decision 1 (ADR-025: `online_judge` in config/models.yaml), or without that key Gemma 4 31B by the
judge's chain, the friend's server first and Google's free copy after it (ADR-020, amended 19 Nov).
The judge's numbers are uncalibrated, so they are named `judge.` and never alert; a night row
`judge_model.<id>` says who judged. Everything goes to `ops.eval_metric` and, as scores, onto the
report's Langfuse trace.

A night's rows (scope `night`) pool its reports, and count its basic reports as `gemini_errors`:
the router doesn't keep a count of failed attempts, and a basic report is what an outage or a
spent quota produces (design D7: shown, never alerted).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx2
from sqlalchemy import Connection, Engine

from patchpulse.agent.llm_cache import ReplayCache
from patchpulse.agent.report import Report
from patchpulse.agent.router import ModelClient, ModelRouter
from patchpulse.agent.tracing import Tracer
from patchpulse.config import Settings
from patchpulse.evals.judge import (
    METRIC_KEYS,
    ItemJudge,
    RouterJudge,
    judge_items,
    judge_metrics,
    online_judge_chain,
)
from patchpulse.evals.records import StoredCase
from patchpulse.evals.scoring import claim_stats
from patchpulse.labeling.limits import RequestLimiter
from patchpulse.labeling.teacher import TextModel
from patchpulse.labeling.teachers import ModelConfig, TeacherModels, load_model_config
from patchpulse.monitoring.alerts import AlertRule, Outcome
from patchpulse.monitoring.store import (
    VERIFIER_REPORTS,
    MetricRow,
    last_reports_pass_rate,
    write_metrics,
)
from patchpulse.pipeline.reports import ScoredRun

log = logging.getLogger("patchpulse.pipeline.online_eval")

ONLINE_ARM = "online"
SCORE_PREFIX = "online."
# A server that's off costs 10 s, not the 5 minutes a busy GPU may take (offline labeling's
# timeout).
SERVER_TIMEOUT = httpx2.Timeout(90.0, connect=10.0)


@dataclass(frozen=True)
class OnlineOutcome:
    reports: int
    judged_items: int
    judge_failed: bool
    units_used: int | None = None  # the month's Langfuse units, for the alert


def make_server_client(
    settings: Settings,
    http: httpx2.Client,
    config: ModelConfig,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> TextModel:
    """The friend's server (ADR-020): one attempt and a short connect timeout; at an outage the
    router moves on and rests it."""
    from patchpulse.labeling.openai_compat import OpenAICompatClient

    if settings.llm_server_url is None or settings.llm_server_key is None:
        raise ValueError("the friend's server needs PP_LLM_SERVER_URL and PP_LLM_SERVER_KEY")
    return OpenAICompatClient(
        settings.llm_server_key.get_secret_value(),
        settings.llm_server_url,
        http,
        config,
        sleep=sleep,
        max_attempts=1,
        timeout=SERVER_TIMEOUT,
    )


def online_judge_router(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    cache_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
) -> ModelRouter:
    """The judge's chain (config/models.yaml), live (nothing cached across nights): the friend's
    server, then Google's Gemma 4 31B; a model whose settings are missing is left out. Each raises
    a timeout or an outage at once: the router moves on and its breaker rests a model that keeps
    failing, and with the deadline checked before each item a stall costs the stage one request
    past its budget, not the night (final review C1)."""
    from patchpulse.evals.judge import judge_chain
    from patchpulse.labeling.gemini import GeminiClient

    models = load_model_config()
    clients: dict[str, ModelClient] = {}
    for name in judge_chain(models):
        config = models.candidates[name]
        if config.provider == "openai_compat":
            if settings.llm_server_url is not None and settings.llm_server_key is not None:
                clients[name] = make_server_client(settings, http, config, sleep=sleep)
            continue
        if settings.gemini_api_key is None:
            continue
        config = config.model_copy(update={"use_fraction": 1.0})
        limiter = RequestLimiter(config, state_path=state_path, clock=clock, sleep=sleep)
        clients[name] = GeminiClient(
            settings.gemini_api_key.get_secret_value(),
            http,
            limiter,
            config,
            sleep=sleep,
            max_attempts=2,  # the second attempt only waits out a per-minute limit
            retry_errors=False,
        )
    if not clients:
        raise ValueError(
            "the online judge needs PP_LLM_SERVER_URL and PP_LLM_SERVER_KEY, or PP_GEMINI_API_KEY"
        )
    chain = [name for name in judge_chain(models) if name in clients]
    return ModelRouter(chain, clients, ReplayCache(cache_path, "live"), clock=clock)


def online_judge(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    cache_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
    models: TeacherModels | None = None,
) -> ItemJudge:
    """The nightly judge: Decision 1 when the online chain starts with a `decisions` model, with
    its limiter on the whole free quota and a second attempt only to wait out a per-minute limit;
    otherwise Gemma's router (`online_judge_router`)."""
    from patchpulse.evals.decision_judge import DecisionJudge
    from patchpulse.labeling.decisions import DecisionClient

    models = models or load_model_config()
    first = models.candidates[online_judge_chain(models)[0]]
    if first.provider != "decisions":
        router = online_judge_router(
            settings, http, state_path=state_path, cache_path=cache_path, clock=clock, sleep=sleep
        )
        return RouterJudge(router)
    if settings.gemini_api_key is None:
        raise ValueError("the online judge needs PP_GEMINI_API_KEY")
    config = first.model_copy(update={"use_fraction": 1.0})
    limiter = RequestLimiter(config, state_path=state_path, clock=clock, sleep=sleep)
    client = DecisionClient(
        settings.gemini_api_key.get_secret_value(),
        http,
        limiter,
        config,
        sleep=sleep,
        max_attempts=2,
        retry_errors=False,
    )
    return DecisionJudge(client, config.id)


def _stored(run: ScoredRun) -> StoredCase:
    result = run.record.result
    version = result.data_version if isinstance(result, Report) else 0
    return StoredCase.from_record(
        run.record, case=run.report_id, arm=ONLINE_ARM, data_version=version, misses=[],
        indexed_reviews=None,
    )  # fmt: skip


def report_metrics(run: ScoredRun, verdicts: dict[str, bool]) -> list[MetricRow]:
    scope = f"report:{run.report_id}"
    today = datetime.now(UTC).date()

    def row(metric: str, value: float | None, n: int | None = None) -> MetricRow:
        return MetricRow("online", metric, scope, today, today, value, None, None, n)

    stats = claim_stats(run.record)
    rows: list[MetricRow] = []
    if stats is not None:
        rate = stats.shipped / stats.drafted if stats.drafted else None
        rows.append(row("pre_verifier_pass_rate", rate, stats.drafted))
        rows += [
            row(f"withheld.{rule}", float(count)) for rule, count in stats.withheld_by_rule.items()
        ]
        rows.append(row("reworded", float(stats.reworded)))
    result = run.record.result
    if isinstance(result, Report):
        passed = result.rule_pass_rates.get("V6")
        rows.append(row("summary_passed", None if passed is None else float(passed)))
    if verdicts:
        judged = judge_metrics({run.report_id: _stored(run)}, verdicts)
        for key in METRIC_KEYS.values():
            estimate = judged.get(key)
            if estimate is not None and estimate.value is not None:
                rows.append(row(f"judge.{key}", float(estimate.value), estimate.n))
    return rows


def run_online_evals(
    engine: Engine,
    runs: Sequence[ScoredRun],
    *,
    judge: ItemJudge | None,
    tracer: Tracer,
    run_id: int,
    today: date,
    deadline: float,
    clock: Callable[[], float],
) -> OnlineOutcome:
    judged_items = 0
    judge_failed = judge is None
    every: list[MetricRow] = []
    drafted = shipped = basic = 0
    for run in runs:
        verdicts: dict[str, bool] = {}
        if judge is not None and clock() < deadline:
            try:
                verdicts = judge(
                    judge_items(_stored(run)), stop=lambda: clock() >= deadline
                ).verdicts
            except Exception as error:  # the verifier's numbers still count
                judge_failed = True
                log.warning("online judge: %s failed (%s)", run.report_id, type(error).__name__)
        judged_items += len(verdicts)
        rows = report_metrics(run, verdicts)
        every += rows
        for row in rows:
            if row.value is not None:
                tracer.score(run.trace_id, SCORE_PREFIX + row.metric, row.value)
        stats = claim_stats(run.record)
        if stats is not None:
            drafted += stats.drafted
            shipped += stats.shipped
        result = run.record.result
        basic += int(run.record.basic or (isinstance(result, Report) and result.basic))
    night = [
        MetricRow("online", "reports", "night", today, today, float(len(runs)), None, None, None),
        MetricRow("online", "gemini_errors", "night", today, today, float(basic), None, None, None),
        MetricRow(
            "online",
            "pre_verifier_pass_rate",
            "night",
            today,
            today,
            shipped / drafted if drafted else None,
            None,
            None,
            drafted,
        ),
    ]
    if judge is not None and judged_items:  # who judged tonight (ADR-025)
        key = f"judge_model.{judge.model_id}"
        night.append(
            MetricRow("online", key, "night", today, today, None, None, None, judged_items)
        )
    with engine.begin() as connection:
        write_metrics(connection, [*every, *night], run_id=run_id)
    log.info(
        "online evals: %d reports, %d items judged%s",
        len(runs),
        judged_items,
        " (the judge failed)" if judge_failed and runs else "",
    )
    return OnlineOutcome(reports=len(runs), judged_items=judged_items, judge_failed=judge_failed)


def verifier_outcome(connection: Connection, rule: AlertRule) -> Outcome:
    """The last 10 reports' pooled pre-verifier pass rate against the rule's floor."""
    pooled = last_reports_pass_rate(connection, reports=VERIFIER_REPORTS)
    if pooled.pass_rate is None or rule.threshold is None:
        return Outcome(rule.id, None, f"verifier: {pooled.reports} reports so far")
    rate = pooled.pass_rate
    body = (
        f"pre_verifier_pass_rate {rate:.3f} over the last {pooled.reports} reports "
        f"({pooled.claims} drafted claims), floor {rule.threshold:.2f}"
    )
    return Outcome(rule.id, rate < rule.threshold, body)


def langfuse_outcome(units_used: int | None, rule: AlertRule) -> Outcome:
    if units_used is None or rule.threshold is None:
        return Outcome(rule.id, None, "langfuse: units not read")
    body = f"{units_used} Langfuse units this month, threshold {rule.threshold:.0f}"
    return Outcome(rule.id, units_used >= rule.threshold, body)


def run_live_online_evals(
    engine: Engine,
    settings: Settings,
    runs: Sequence[ScoredRun],
    *,
    run_id: int,
    today: date,
    clock: Callable[[], float],
    deadline: float,
) -> OnlineOutcome:
    """The nightly stage: the online judge, and the reports stage's tracer and its month count."""
    import tempfile
    from contextlib import ExitStack
    from dataclasses import replace

    from patchpulse.agent.tracing import LangfuseTracer
    from patchpulse.pipeline.reports import _search, _tracer

    def now() -> datetime:
        return datetime.now(UTC)

    with ExitStack() as stack:
        http = stack.enter_context(httpx2.Client())
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        judge: ItemJudge | None
        try:
            judge = online_judge(
                settings,
                http,
                state_path=scratch / "gemini-requests.json",
                cache_path=scratch / "judge.sqlite",
                clock=now,
            )
        except ValueError as error:  # no judge tonight; the verifier's numbers still count
            log.warning("online judge: %s", error)
            judge = None
        tracer = _tracer(stack, settings, _search(stack, settings))
        outcome = run_online_evals(
            engine, runs, judge=judge, tracer=tracer, run_id=run_id, today=today,
            deadline=deadline, clock=clock,
        )  # fmt: skip
        units = tracer.units.used() if isinstance(tracer, LangfuseTracer) else None
        return replace(outcome, units_used=units)
