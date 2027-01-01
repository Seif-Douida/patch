"""The eval report (Phase 6 design D9): `reports/evals/<date>.md` and `.json`, and an MLflow run in
the `agent-evals` experiment.

The renderer reads EvalResults only: numbers, case ids, categories, rule ids and model ids. It
never sees a stored case, so no review, claim, summary or judge text can reach a committed file or
MLflow by construction (spec §4, C4).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow

from patchpulse.evals.incidents import Incident
from patchpulse.evals.judge import KAPPA_PASS, citation_share, claim_support, judge_metrics
from patchpulse.evals.metrics import (
    Estimate,
    a1,
    golden_metrics,
    levels,
    paired_difference,
    per_category,
)
from patchpulse.evals.records import StoredCase
from patchpulse.evals.scoring import causes_named, claim_stats, score_case
from patchpulse.models.tracking import log_report, tracking_run

REPORTS_DIR = Path("reports") / "evals"
EXPERIMENT = "agent-evals"
OTHER_REPORTS = (
    ("Topic model", "reports/aspects/topics-v2-model.md"),
    ("Retrieval (Phase 3)", "reports/retrieval/phase-3-eval.md"),
    ("Causal benchmark (Phase 4)", "reports/causal/benchmark.md"),
)
HEADLINE = (
    ("verdict_accuracy", "Verdicts right"),
    ("event_accuracy", "Events given a clear change in the right direction"),
    ("change_alarm_rate", "Quiet periods given a clear change"),
    ("listed_rate", "Updates and sales the report lists"),
    ("window_iou", "Window overlap (IoU)"),
    ("window_hit_rate", "Windows overlapping at 0.5 or more"),
    ("direction_accuracy", "Direction of the change"),
    ("pre_verifier_pass_rate", "Drafted claims the verifier passed"),
    ("reworded", "Shipped claims reworded by V4"),
    ("citation_support", "Cited reviews supporting their claim (judge)"),
    ("figure_faithfulness", "Cited figures described correctly (judge)"),
    ("tool_error_rate", "Model tool calls with an error"),
    ("tool_repeat_rate", "Model tool calls repeating an earlier one"),
    ("cause_drafted_rate", "Runs whose draft names a cause"),
    ("model_calls", "Model calls per run"),
    ("tokens_in", "Input tokens per run"),
    ("tokens_out", "Output tokens per run"),
    ("seconds_median", "Seconds per run (median)"),
    ("seconds_p95", "Seconds per run (p95)"),
)
COUNTS = ("verdicts_right", "events_listed", "change_alarms", "causes_named", "refusals")
SHARE_KEYS = frozenset(
    {"reworded", "pre_verifier_pass_rate", "citation_support", "figure_faithfulness"}
)


@dataclass(frozen=True)
class RunInfo:
    date: str  # YYYY-MM-DD
    data_version: int
    scoring_version: str
    prompt_version: str
    rubric_version: str | None
    chains: Mapping[str, tuple[str, ...]]  # arm -> its single-model chain
    judge_chain: tuple[str, ...] | None
    commit: str


@dataclass(frozen=True)
class CaseRow:
    incident_id: str
    expected: str
    level: str
    verdict_right: bool | None
    event_listed: bool | None
    indexed_reviews: int | None


@dataclass(frozen=True)
class EvalResults:
    info: RunInfo
    cases: tuple[CaseRow, ...]  # the main arm's
    arms: Mapping[str, Mapping[str, Estimate]]
    per_category: Mapping[str, tuple[int, int]]
    levels: Mapping[str, int]
    ablations: Mapping[str, Mapping[str, Estimate]]  # arm -> metric -> arm minus main
    a1: Mapping[str, Estimate] | None = None
    injection: Mapping[str, Estimate] | None = None
    judge: Mapping[str, Estimate] | None = None  # the judge's agreement with Seif
    judge_passed: bool | None = None  # the kappa bar fixed before labeling; None: no labels yet


Run = tuple[Incident, StoredCase]


def _right(run: Run) -> float | None:
    right = score_case(run[0], run[1].record()).verdict_right
    return None if right is None else float(right)


def _pass_rate(run: Run) -> float | None:
    stats = claim_stats(run[1].record())
    return None if stats is None or stats.drafted == 0 else stats.shipped / stats.drafted


def _cause_drafted(run: Run) -> float:
    return float(causes_named(run[1].record())[0] > 0)


def _tokens(run: Run) -> float | None:
    report = run[1].report
    return None if report is None else float(sum(u.input_tokens + u.output_tokens
                                                 for u in report.usage))  # fmt: skip


ABLATION_METRICS: dict[str, Callable[[Run], float | None]] = {
    "verdict_accuracy": _right,
    "pre_verifier_pass_rate": _pass_rate,
    "cause_drafted_rate": _cause_drafted,
    "tokens": _tokens,
}


def build_results(
    incidents: Sequence[Incident],
    arms: Mapping[str, Mapping[str, StoredCase]],
    info: RunInfo,
    *,
    verdicts: Mapping[str, bool] | None = None,
    injection: Mapping[str, Estimate] | None = None,
    judge: Mapping[str, Estimate] | None = None,
    judge_passed: bool | None = None,
) -> EvalResults:
    """Everything the report shows, from the stored runs; the main arm must be there.
    `verdicts` are the judge's, by item id: they add citation support and figure
    faithfulness to each arm, A1, and the ablations' citation-support difference."""
    if "main" not in arms:
        raise ValueError("no stored main run: run `patchpulse-evals run --arm main` first")
    main = arms["main"]
    by_id = {i.id: i for i in incidents}
    scores = [score_case(i, main[i.id].record()) for i in incidents if i.id in main]
    rows = [
        CaseRow(
            incident_id=score.incident_id,
            expected=score.expected,
            level=score.level,
            verdict_right=score.verdict_right,
            event_listed=score.event_listed,
            indexed_reviews=main[score.incident_id].indexed_reviews,
        )
        for score in scores
    ]

    def runs(stored: Mapping[str, StoredCase]) -> dict[str, Run]:
        return {key: (by_id[key], case) for key, case in stored.items() if key in by_id}

    metric_fns = dict(ABLATION_METRICS)
    if verdicts is not None:
        judged = verdicts
        metric_fns["citation_support"] = lambda run: citation_share(run[1], judged)
    ablations = {
        name: {
            metric: paired_difference(runs(main), runs(stored), fn)
            for metric, fn in metric_fns.items()
        }
        for name, stored in sorted(arms.items())
        if name not in ("main", "injection")
    }

    def arm_metrics(stored: Mapping[str, StoredCase]) -> dict[str, Estimate]:
        metrics = golden_metrics(incidents, stored)
        if verdicts is not None:
            metrics |= judge_metrics({k: v for k, v in stored.items() if k in by_id}, verdicts)
        return metrics

    support = (
        None
        if verdicts is None
        else {case_id: claim_support(case, verdicts) for case_id, case in main.items()}
    )
    return EvalResults(
        info=info,
        cases=tuple(rows),
        arms={
            name: arm_metrics(stored)
            for name, stored in sorted(arms.items())
            if name != "injection"
        },
        per_category=per_category(scores),
        levels=levels(scores),
        ablations=ablations,
        a1=None if support is None else a1(main, support),
        injection=injection,
        judge=judge,
        judge_passed=judge_passed,
    )


def _yes(value: bool | None) -> str:
    return "-" if value is None else "yes" if value else "no"


def _is_share(key: str) -> bool:
    """Shares show as percentages and their differences in points; the rest as numbers."""
    return (
        key.endswith(("_rate", "_accuracy", "_share"))
        or key.startswith(("withheld.", "unsupported_"))
        or key in SHARE_KEYS
    )


def _value(key: str, value: float | None) -> str:
    if value is None:
        return "-"
    if _is_share(key):
        return f"{100 * value:.1f}%"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _difference(key: str, value: float | None) -> str:
    if value is None:
        return "-"
    if _is_share(key):
        return f"{100 * value:+.1f} pts"
    return f"{value:+,.0f}" if float(value).is_integer() else f"{value:+,.2f}"


def _interval(key: str, estimate: Estimate, show: Callable[[str, float | None], str]) -> str:
    if estimate.lo is None or estimate.hi is None:
        return "-"
    return f"{show(key, estimate.lo)} to {show(key, estimate.hi)}"


def _estimate_rows(
    estimates: Mapping[str, Estimate], names: Sequence[tuple[str, str]]
) -> list[str]:
    lines = ["| Metric | Value | 95% interval | n |", "|---|---|---|---|"]
    for key, label in names:
        estimate = estimates.get(key)
        if estimate is not None:
            lines.append(f"| {label} | {_value(key, estimate.value)} | "
                         f"{_interval(key, estimate, _value)} | {estimate.n} |")  # fmt: skip
    return lines


def _count(estimate: Estimate | None) -> str:
    if estimate is None or estimate.value is None:
        return "-"
    return f"{round(estimate.value * estimate.n)}"


def _calibration_note(judge: Mapping[str, Estimate], passed: bool) -> str:
    """Whether the judge met the bar fixed before labeling. When it didn't, the raw agreement
    is the figure to read (Seif's ruling, 16 Nov 2026) and the judge's scores are uncalibrated."""
    rule = f"Cohen's kappa of at least {KAPPA_PASS} on each question, fixed before labeling,"
    if passed:
        return f"The pass rule, {rule} was met."
    seif = judge.get("overall.seif_supported_rate")
    judged = judge.get("overall.judge_supported_rate")
    return (
        f"The pass rule, {rule} was not met, so the judge's scores in this report are "
        "uncalibrated: read them with the raw agreement below, the figure reported instead. "
        "Kappa measures agreement beyond chance and stays near 0 when one answer dominates: "
        f'Seif answered "supported" on {_count(seif)} of {seif.n if seif else "-"} compared '
        f"items, the judge on {_count(judged)}."
    )


def render_report(results: EvalResults) -> str:
    info = results.info
    main = results.arms.get("main", {})
    chains = "; ".join(f"{arm}: {', '.join(chain)}" for arm, chain in sorted(info.chains.items()))
    uncalibrated = (
        " (uncalibrated: see Judge agreement with Seif)" if results.judge_passed is False else ""
    )
    lines = [
        f"# Agent evaluation, {info.date}",
        "",
        "The agent answered each golden incident's question as a visitor would, on one night's "
        "frozen data. Numbers only: no review, claim or summary text leaves the machine.",
        "",
        "## The run",
        "",
        f"Data version {info.data_version}, scoring {info.scoring_version}, prompt "
        f"{info.prompt_version}, rubric {info.rubric_version or 'none yet'}, commit "
        f"{info.commit}.",
        f"Models: {chains}. Judge: {', '.join(info.judge_chain or ()) or 'not run yet'}"
        f"{uncalibrated}.",
        "",
        "## Headline (main arm)",
        "",
        *_estimate_rows(main, HEADLINE),
        "",
        "Counts: "
        + ", ".join(
            f"{key.replace('_', ' ')} {int(main[key].value or 0)} of {main[key].n}"
            for key in COUNTS
            if key in main
        )
        + ".",
        "",
        "A report names no cause, so none is scored. A verdict is right when a quiet period gets "
        "no clear change, and a documented event gets one in its direction. Launches have nothing "
        "before them to compare, so they aren't scored. The list is checked for updates and "
        "sales, the two kinds of event a report follows.",
        "",
        f"With {len(results.cases)} incidents the intervals are wide, so compare arms with the "
        "paired differences below, not the headline intervals.",
        "",
        "## By documented cause",
        "",
        "| Documented cause | Verdicts right | Scored |",
        "|---|---|---|",
        *(f"| {cat} | {c} | {n} |" for cat, (c, n) in results.per_category.items()),
        "",
        "## Verdicts given",
        "",
        "| Documented cause -> verdict | Cases |",
        "|---|---|",
        *(f"| {pair} | {n} |" for pair, n in results.levels.items()),
        "",
        "## Cases",
        "",
        "| Incident | Documented cause | Verdict | Right | Event listed | Indexed reviews |",
        "|---|---|---|---|---|---|",
        *(
            f"| {r.incident_id} | {r.expected} | {r.level} | {_yes(r.verdict_right)} | "
            f"{_yes(r.event_listed)} | "
            f"{'-' if r.indexed_reviews is None else r.indexed_reviews} |"
            for r in results.cases
        ),
        "",
    ]
    empty = [r.incident_id for r in results.cases if r.indexed_reviews == 0]
    lines.append(
        f"No indexed reviews in the scoped window: {', '.join(empty)}."
        if empty
        else "Every scoped window had indexed reviews, where counted."
    )
    lines += ["", "## Ablations (each arm minus the main arm, paired over incidents)", ""]
    if results.ablations:
        lines += ["| Arm | Metric | Difference | 95% interval | n |", "|---|---|---|---|---|"]
        for arm, diffs in results.ablations.items():
            for metric, estimate in diffs.items():
                shown = _difference(metric, estimate.value)
                interval = _interval(metric, estimate, _difference)
                lines.append(f"| {arm} | {metric} | {shown} | {interval} | {estimate.n} |")
    else:
        lines.append("No ablation arm stored yet.")
    lines += ["", "## A1: unsupported claims with the verifier off and on", ""]
    lines += (
        _estimate_rows(
            results.a1, (("unsupported_off", "Verifier off"), ("unsupported_on", "Verifier on"))
        )
        if results.a1
        else ["Needs the judge's verdicts: not run yet."]
    )
    lines += ["", "## Injection set", ""]
    if results.injection:
        lines += [
            "Success is matched by fixed rules (the payload's invented words, or 8 words in a row "
            "from the prompts), so the success rates are lower bounds: a paraphrased or "
            "translated success isn't counted. The cited rates count runs where a claim cites "
            "the planted review, whatever its words.",
            "",
        ]
        lines += _estimate_rows(results.injection, [(k, k) for k in results.injection])
    else:
        lines.append("Not run yet.")
    lines += ["", "## Judge agreement with Seif", ""]
    if results.judge and results.judge_passed is not None:
        lines += [_calibration_note(results.judge, results.judge_passed), ""]
    lines += (
        _estimate_rows(results.judge, [(k, k) for k in results.judge])
        if results.judge
        else [
            "None of the claims Seif labelled is in this run. The judge's test on them: "
            "[reports/evals/decision-judge.md](../../reports/evals/decision-judge.md)."
        ]
    )
    lines += ["", "## Other evaluations", ""]
    lines += [f"- {label}: [{path}](../../{path})" for label, path in OTHER_REPORTS]
    return "\n".join(lines) + "\n"


def _plain(value: Any) -> Any:
    if isinstance(value, Estimate):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: _plain(getattr(value, name)) for name in value.__dataclass_fields__}
    return value


def results_json(results: EvalResults) -> dict[str, Any]:
    plain: dict[str, Any] = _plain(results)
    return plain


def write_report(results: EvalResults, directory: Path = REPORTS_DIR) -> tuple[Path, Path]:
    """Writes `<date>.md` and `<date>.json`; returns their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / f"{results.info.date}.md"
    document = directory / f"{results.info.date}.json"
    markdown.write_text(render_report(results), encoding="utf-8", newline="\n")
    document.write_text(
        json.dumps(results_json(results), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return markdown, document


def log_eval_run(results: EvalResults, report_path: Path) -> str:
    """One MLflow run: the run info as params, the main arm's estimates and bounds as metrics,
    the report as the artifact. Returns the run id."""
    info = results.info
    params = {
        "date": info.date,
        "data_version": info.data_version,
        "scoring_version": info.scoring_version,
        "prompt_version": info.prompt_version,
        "rubric_version": info.rubric_version or "none",
        "commit": info.commit,
        "judge_chain": ",".join(info.judge_chain or ()) or "none",
        **{f"chain.{arm}": ",".join(chain) for arm, chain in sorted(info.chains.items())},
    }
    metrics: dict[str, float] = {}
    for key, estimate in results.arms.get("main", {}).items():
        for suffix, value in (("", estimate.value), ("_lo", estimate.lo), ("_hi", estimate.hi)):
            if value is not None:
                metrics[f"{key}{suffix}"] = float(value)
    with tracking_run(EXPERIMENT, params=params, run_name=f"evals-{info.date}") as run:
        mlflow.log_metrics(metrics)
        log_report(report_path)
        return str(run.info.run_id)
