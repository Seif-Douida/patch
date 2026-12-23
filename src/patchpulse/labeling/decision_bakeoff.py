"""The labeller's gold-set test (ADR-025): does Gemini Decision 1 replace Gemma as labeller?

Decision 1 labels the gold dev reviews with prompt d1, exactly as the nightly spot-check would, and
is scored against Claude's gold labels with the October bake-off's metrics, bootstrap and seed.
Gemma is never asked: its side is the prompt-v1 labels already cached for the self-hosted copy, or
else for Google's copy (`pick_baseline`). Decision 1's labels are cached as they come, so a rerun
after a quota or outage stop asks only for the reviews still missing.

The rule (`switches`) was fixed in ADR-025 before the first request. The per-aspect and per-language
scores are reported only. The report and the MLflow run hold ids, counts and scores only, never
review text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
from numpy.typing import NDArray

from patchpulse.labeling.bakeoff import (
    BAKEOFF_SEED,
    CandidateResult,
    PairedDifference,
    aspect_matrix,
    macro_f1_scorer,
)
from patchpulse.labeling.cache import LabelCache
from patchpulse.labeling.decision_labeller import (
    DECISION_MODEL,
    DECISION_PROMPT_VERSION,
    YES_CUTOFF,
    DecisionLabeller,
)
from patchpulse.labeling.decisions import CONTENT_BLOCKS, Decider, DecisionAnswer, refusal_code
from patchpulse.labeling.llm import TeacherRequestError
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import PROMPT_VERSION, ReviewIn, label_reviews_with, prompt_hash
from patchpulse.labeling.teachers import ModelConfig
from patchpulse.models.metrics import bootstrap_ci, macro_f1, paired_bootstrap_ci, prf
from patchpulse.models.text import CLEANING_VERSION
from patchpulse.models.tracking import log_ids_hash, log_report, tracking_run

DECISION_CACHE_NAME = f"decisions/{DECISION_MODEL}"  # its ModelConfig.cache_name
BASELINES = ("selfhosted-gemma-4-31b", "gemma-4-31b")  # in preference order
REPORT_PATH = Path("reports/aspects/decision-bakeoff.md")
EXPERIMENT = "decision-bakeoff"
RULE = (
    "A job switches unless the paired 95% interval of (Decision 1 minus Gemma) lies entirely "
    "below 0."
)
SMOKE_REVIEW = "Stutters every few seconds since the patch, and it crashed twice tonight."


def switches(pair: PairedDifference) -> bool:
    """ADR-025's rule, the one place it lives: switch unless the interval is entirely below 0."""
    return pair.high >= 0


@dataclass(frozen=True)
class DecisionTestResult:
    n_reviews: int
    decision: CandidateResult
    baseline: CandidateResult
    paired: PairedDifference  # a = Decision 1, b = the baseline
    switch: bool
    prompt_hash: str  # d1's
    baseline_prompt_hash: str  # prompt v1's
    review_ids: tuple[int, ...]
    stopped_for_quota: bool = False
    stopped_for_outage: bool = False
    # language -> (reviews, Decision 1's macro-F1, the baseline's): reported only
    by_language: dict[str, tuple[int, float, float]] = field(default_factory=dict)
    # Google's code (or "http_<status>") -> reviews it refused in this run, left unlabelled
    refused: dict[str, int] = field(default_factory=dict)


def why_no_verdict(result: DecisionTestResult) -> str | None:
    """Why the run can't give a verdict, or None. A content-blocked review counts as no aspect,
    as the plan fixed; any other refusal means Decision 1 wasn't fairly asked."""
    if result.stopped_for_quota:
        return "the daily quota ran out"
    if result.stopped_for_outage:
        return "Google stayed down"
    other = {code: n for code, n in sorted(result.refused.items()) if code not in CONTENT_BLOCKS}
    if other:
        count = sum(other.values())
        codes = ", ".join(f"{code} {n}" for code, n in other.items())
        noun = "review was" if count == 1 else "reviews were"
        return f"{count} {noun} refused for a reason other than a content block ({codes})"
    return None


class _Meter:
    """Counts Decision 1's answered requests, the input tokens Google counted, and the
    refusals by code (the labeller skips a refused review)."""

    def __init__(self, client: Decider) -> None:
        self.client = client
        self.calls = 0
        self.tokens = 0
        self.refused: dict[str, int] = {}

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        try:
            answer = self.client.decide(input_text, questions)
        except TeacherRequestError as error:
            code = refusal_code(error)
            self.refused[code] = self.refused.get(code, 0) + 1
            raise
        self.calls += 1
        self.tokens += answer.input_tokens
        return answer


def pick_baseline(
    cache: LabelCache, ids: Sequence[int], candidates: Mapping[str, ModelConfig]
) -> str | None:
    """The first of `BASELINES` with a cached prompt-v1 label for every id, or None."""
    digest = prompt_hash()
    for name in BASELINES:
        config = candidates.get(name)
        if config is not None and not cache.missing(
            ids, model=config.cache_name, prompt_hash=digest
        ):
            return name
    return None


def _scored(
    name: str,
    model_id: str,
    truth: NDArray[np.bool_],
    labels: Mapping[int, frozenset[str]],
    ids: Sequence[int],
    *,
    calls: int,
    samples: int,
    seed: int,
) -> tuple[CandidateResult, NDArray[np.bool_]]:
    """Scored as the bake-off scores a candidate; a review without a label is "no aspect"."""
    predicted = aspect_matrix([labels.get(i, frozenset()) for i in ids])
    scores = prf(truth, predicted)
    result = CandidateResult(
        name=name,
        model_id=model_id,
        f1={c: float(v) for c, v in zip(V1_ASPECTS, scores.f1, strict=True)},
        support={c: int(v) for c, v in zip(V1_ASPECTS, scores.support, strict=True)},
        macro_f1=macro_f1(truth, predicted),
        macro_f1_ci=bootstrap_ci(
            macro_f1_scorer(truth, predicted), len(ids), samples=samples, seed=seed
        ),
        reviews_per_day=None,
        calls=calls,
        labeled=len(labels),
        missing=len(ids) - len(labels),
        precision={c: float(v) for c, v in zip(V1_ASPECTS, scores.precision, strict=True)},
        recall={c: float(v) for c, v in zip(V1_ASPECTS, scores.recall, strict=True)},
    )
    return result, predicted


def _by_language(
    ids: Sequence[int],
    languages: Mapping[int, str],
    truth: NDArray[np.bool_],
    decision: NDArray[np.bool_],
    baseline: NDArray[np.bool_],
) -> dict[str, tuple[int, float, float]]:
    rows: dict[str, list[int]] = {}
    for row, review_id in enumerate(ids):
        rows.setdefault(languages.get(review_id, "unknown"), []).append(row)
    ordered = sorted(rows.items(), key=lambda item: (-len(item[1]), item[0]))
    return {
        language: (
            len(group),
            macro_f1(truth[group], decision[group]),
            macro_f1(truth[group], baseline[group]),
        )
        for language, group in ordered
    }


def run_decision_test(
    reviews: Sequence[ReviewIn],
    gold: Mapping[int, frozenset[str]],
    *,
    labeller: DecisionLabeller,
    cache: LabelCache,
    baseline: str,
    baseline_config: ModelConfig,
    languages: Mapping[int, str],
    seed: int = BAKEOFF_SEED,
    samples: int = 2000,
) -> DecisionTestResult:
    """Label what isn't cached with Decision 1, then score both against gold; Gemma isn't asked."""
    ids = [review.review_id for review in reviews]
    truth = aspect_matrix([gold[i] for i in ids])
    digest = labeller.prompt_hash()
    meter = _Meter(labeller.client)
    run = label_reviews_with(DecisionLabeller(meter), cache, reviews, model=DECISION_CACHE_NAME)
    if meter.calls:
        cache.add_usage(
            model=DECISION_CACHE_NAME,
            prompt_hash=digest,
            calls=meter.calls,
            tokens=meter.tokens,
            labeled=run.labeled,
        )
    usage = cache.usage(model=DECISION_CACHE_NAME, prompt_hash=digest)
    decision, decision_rows = _scored(
        DECISION_MODEL,
        DECISION_MODEL,
        truth,
        cache.get_many(ids, model=DECISION_CACHE_NAME, prompt_hash=digest),
        ids,
        calls=usage.calls if usage else 0,
        samples=samples,
        seed=seed,
    )
    baseline_digest = prompt_hash()
    base, base_rows = _scored(
        baseline,
        baseline_config.id,
        truth,
        cache.get_many(ids, model=baseline_config.cache_name, prompt_hash=baseline_digest),
        ids,
        calls=0,  # none in this test: its labels were paid for earlier
        samples=samples,
        seed=seed,
    )
    low, high = paired_bootstrap_ci(
        macro_f1_scorer(truth, decision_rows),
        macro_f1_scorer(truth, base_rows),
        len(ids),
        samples=samples,
        seed=seed,
    )
    paired = PairedDifference(
        DECISION_MODEL, baseline, decision.macro_f1 - base.macro_f1, low, high
    )
    return DecisionTestResult(
        n_reviews=len(ids),
        decision=decision,
        baseline=base,
        paired=paired,
        switch=switches(paired),
        prompt_hash=digest,
        baseline_prompt_hash=baseline_digest,
        review_ids=tuple(ids),
        stopped_for_quota=run.stopped_for_quota,
        stopped_for_outage=run.stopped_for_outage,
        by_language=_by_language(ids, languages, truth, decision_rows, base_rows),
        refused=dict(sorted(meter.refused.items())),
    )


def render_decision_report(result: DecisionTestResult) -> str:
    decision, baseline, pair = result.decision, result.baseline, result.paired
    lines = [
        f"# Decision 1 against Gemma: gold dev ({result.n_reviews} reviews)",
        "",
        f"Decision 1 (`{decision.model_id}`) labels each review with prompt "
        f"{DECISION_PROMPT_VERSION} (hash `{result.prompt_hash[:12]}`): one yes/no question per "
        f"aspect, yes at a probability of at least {YES_CUTOFF}. The baseline, {baseline.name} "
        f"(`{baseline.model_id}`), is scored from its cached prompt {PROMPT_VERSION} labels (hash "
        f"`{result.baseline_prompt_hash[:12]}`); it was asked nothing. Truth: Claude's gold "
        f"labels. Cleaning {CLEANING_VERSION}. Macro-F1 averages all {len(V1_ASPECTS)} aspects; an "
        "aspect with no gold positives in dev scores 0 for both. A review without a label counts "
        "as no aspect.",
        "",
        f"Rule fixed before the run (ADR-025): {RULE} Here the measure is macro-F1 on gold dev, "
        "with the October bake-off's paired bootstrap.",
        "",
        "| Labeller | Model | Macro-F1 (95% CI) | Unlabeled |",
        "|---|---|---|---|",
    ]
    for c in (decision, baseline):
        low, high = c.macro_f1_ci
        lines.append(
            f"| {c.name} | `{c.model_id}` | {c.macro_f1:.3f} ({low:.3f} to {high:.3f}) | "
            f"{c.missing} |"
        )
    lines += [
        "",
        "## Per aspect",
        "",
        f"| Aspect | Gold positives | {decision.name} P | R | F1 | {baseline.name} P | R | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for code in V1_ASPECTS:
        cells = " | ".join(
            f"{c.precision.get(code, 0.0):.2f} | {c.recall.get(code, 0.0):.2f} | "
            f"{c.f1.get(code, 0.0):.2f}"
            for c in (decision, baseline)
        )
        lines.append(f"| {code} | {decision.support.get(code, 0)} | {cells} |")
    lines += [
        "",
        "## By language (reported only: it decides nothing)",
        "",
        "Each macro-F1 averages all ten aspects, so an aspect with no gold positives in a "
        "language scores 0 there for both, and small languages score low.",
        "",
        f"| Language | Reviews | {decision.name} macro-F1 | {baseline.name} macro-F1 |",
        "|---|---|---|---|",
    ]
    for language, (n, decision_f1, baseline_f1) in result.by_language.items():
        lines.append(f"| {language} | {n} | {decision_f1:.3f} | {baseline_f1:.3f} |")
    verdict = (
        "**Switch**: the interval doesn't lie entirely below 0."
        if result.switch
        else "**Stay**: the interval lies entirely below 0."
    )
    if result.refused:
        refused = ", ".join(f"{code} {n}" for code, n in result.refused.items())
        lines += ["", f"Refused by Google in this run, counted as no aspect: {refused}."]
    lines += [
        "",
        "## Paired difference in macro-F1",
        "",
        "| Pair | Difference | 95% CI |",
        "|---|---|---|",
        f"| {pair.a} minus {pair.b} | {pair.difference:+.3f} | "
        f"{pair.low:+.3f} to {pair.high:+.3f} |",
        "",
        verdict,
        "",
    ]
    return "\n".join(lines)


def log_decision_test(result: DecisionTestResult, report: Path) -> str:
    """One MLflow run in `decision-bakeoff` with both labellers' scores; returns its run id."""
    params = {
        "prompt_version": DECISION_PROMPT_VERSION,
        "prompt_hash": result.prompt_hash,
        "yes_cutoff": YES_CUTOFF,
        "baseline": result.baseline.name,
        "baseline_prompt_hash": result.baseline_prompt_hash,
        "cleaning_version": CLEANING_VERSION,
    }
    tags = {"decision": "switch" if result.switch else "stay"}
    with tracking_run(EXPERIMENT, params=params, tags=tags) as run:
        log_ids_hash("dev", result.review_ids)
        pair = result.paired
        metrics = {
            "difference": pair.difference,
            "difference_low": pair.low,
            "difference_high": pair.high,
        }
        for prefix, c in (("decision", result.decision), ("baseline", result.baseline)):
            metrics |= {
                f"{prefix}.macro_f1": c.macro_f1,
                f"{prefix}.macro_f1_low": c.macro_f1_ci[0],
                f"{prefix}.macro_f1_high": c.macro_f1_ci[1],
                f"{prefix}.missing": float(c.missing),
            }
            metrics |= {f"{prefix}.f1.{code}": value for code, value in c.f1.items()}
        mlflow.log_metrics(metrics)
        log_report(report)
        return str(run.info.run_id)
