"""The Decision judge (ADR-025): Gemini Decision 1 answers each judge item as one yes/no question.

- **Rubric:** evals/judge/rubric-decision.md, rubric v2's two questions as one section each, less
  the answer format. Its version is the first 12 hex digits of its SHA-256; ADR-025 records it.
- **Input:** the evidence Gemma sees (`judge.judge_prompt`) without the question line: the data
  warning, the claim, and the review excerpt or the figure, escaped the same way.
- **Question:** `supported`, with the item's section as its instructions; supported at a
  probability of at least `YES_CUTOFF`, the labeller's cut-off, never tuned.
- An item with no evidence is unsupported without asking, as `judge.judge` does. A refused
  request leaves that item unjudged; an outage or a spent quota leaves it and the rest unjudged.
- Answers go through the eval cache under the model's name, keyed by the rubric version and the
  input, so a rerun asks only what's new and a changed rubric asks again.

The test (`judge_test`) scores raw agreement with Seif's sure labels of the calibration sample,
Decision 1 against Gemma's cached verdicts on the same items, under ADR-025's rule (`switches`).
Its report holds numbers only. The live run is Seif's command: it sends claims and review excerpts
to Google's free tier.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from patchpulse.agent.llm_cache import CachedAnswer, ReplayCache
from patchpulse.agent.untrusted import DATA_NOT_INSTRUCTIONS
from patchpulse.evals.judge import (
    KINDS,
    PROGRESS_EVERY,
    QUESTION_NAMES,
    ItemKind,
    JudgeItem,
    JudgeLabel,
    JudgeRun,
    _escape,
    rubric_version,
)
from patchpulse.evals.metrics import EVAL_SEED, SAMPLES
from patchpulse.labeling.decision_labeller import DECISION_MODEL, YES_CUTOFF
from patchpulse.labeling.decisions import CONTENT_BLOCKS, Decider, refusal_code
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError
from patchpulse.models.metrics import paired_bootstrap_ci

if TYPE_CHECKING:  # pandas: the jobs image builds the nightly judge from this module without it
    from patchpulse.labeling.bakeoff import PairedDifference

log = logging.getLogger("patchpulse.evals")

DECISION_RUBRIC_PATH = Path("evals") / "judge" / "rubric-decision.md"
GEMMA_JUDGE_CHAIN = ("selfhosted-gemma-4-31b", "gemma-4-31b")
GEMMA = "gemma-4-31b"  # both copies, as one judge
REPORT_PATH = Path("reports") / "evals" / "decision-judge.md"
QUESTION = "supported"


def decision_rubric_version() -> str:
    return rubric_version(DECISION_RUBRIC_PATH)


def rubric_sections() -> dict[ItemKind, str]:
    """Each kind's section of the Decision rubric, without its heading."""
    text = DECISION_RUBRIC_PATH.read_text(encoding="utf-8")
    chunks = {
        heading.strip(): body.strip()
        for heading, _, body in (chunk.partition("\n") for chunk in text.split("\n## ")[1:])
    }
    missing = [kind for kind in KINDS if kind not in chunks]
    if missing:
        raise ValueError(f"{DECISION_RUBRIC_PATH} has no section for {', '.join(missing)}")
    return {kind: chunks[kind] for kind in KINDS}


def decision_input(item: JudgeItem) -> str:
    """The data warning, the claim and its evidence, escaped as `judge_prompt` escapes them."""
    tag = "review" if item.kind == "citation" else "figure"
    return (
        f"{DATA_NOT_INSTRUCTIONS}\n<claim>{_escape(item.claim_text)}</claim>\n"
        f"<{tag}>{_escape(item.evidence)}</{tag}>"
    )


def decision_key(item: JudgeItem, version: str) -> str:
    """The eval cache's key for an item's answer: the rubric version and the input."""
    payload = json.dumps([version, decision_input(item)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecisionJudgeRun(JudgeRun):
    """`unanswered` counts only the items a stop, an outage or the quota left; an item Google
    refused is in `refused` with its code, never cached, and asked again on the next run."""

    refused: dict[str, str] = field(default_factory=dict)  # item id -> Google's code


def why_no_verdict(run: DecisionJudgeRun) -> str | None:
    """Why the judge test can't give a verdict, or None. A content-blocked item is left out of
    the test (as a label Gemma never answered would be); any other refusal means Decision 1
    wasn't fairly asked."""
    if run.unanswered:
        return f"{run.unanswered} items unanswered: Google stopped answering or the quota ran out"
    other: dict[str, int] = {}
    for code in run.refused.values():
        if code not in CONTENT_BLOCKS:
            other[code] = other.get(code, 0) + 1
    if other:
        count = sum(other.values())
        codes = ", ".join(f"{code} {n}" for code, n in sorted(other.items()))
        noun = "item was" if count == 1 else "items were"
        return f"{count} {noun} refused for a reason other than a content block ({codes})"
    return None


def decision_judge(
    items: Sequence[JudgeItem],
    decider: Decider,
    *,
    cache: ReplayCache | None = None,
    stop: Callable[[], bool] | None = None,
) -> DecisionJudgeRun:
    """Each item's verdict from Decision 1, one request an item. `stop` is asked before each
    item: once it says so, the rest stay unjudged. Logs hold item ids and codes, never Google's
    messages, which could quote the evidence."""
    sections = rubric_sections()
    version = decision_rubric_version()
    verdicts: dict[str, bool] = {}
    refused: dict[str, str] = {}
    asked = cached = blank = unanswered = 0
    for n, item in enumerate(items, start=1):
        if stop is not None and stop():
            unanswered += len(items) - n + 1
            break
        if n % PROGRESS_EVERY == 0:
            log.info("decision judge: item %d of %d", n, len(items))
        if not item.evidence:
            verdicts[item.item_id] = False
            blank += 1
            continue
        key = decision_key(item, version)
        hit = cache.get(DECISION_MODEL, key) if cache is not None else None
        if hit is not None:
            probability = float(json.loads(hit.text)[QUESTION])
            cached += 1
        else:
            try:
                answer = decider.decide(decision_input(item), {QUESTION: sections[item.kind]})
            except (TeacherUnavailableError, QuotaExhaustedError) as error:
                name = type(error).__name__
                log.warning("decision judge: stopped at item %d of %d (%s)", n, len(items), name)
                unanswered += len(items) - n + 1
                break
            except TeacherRequestError as error:
                refused[item.item_id] = refusal_code(error)
                log.warning("decision judge: %s refused (%s)", item.item_id, refused[item.item_id])
                continue
            probability = answer.noul[QUESTION]
            if cache is not None:
                text = json.dumps({QUESTION: probability})
                cache.put(DECISION_MODEL, key, CachedAnswer(text, answer.input_tokens, 0))
            asked += 1
        verdicts[item.item_id] = probability >= YES_CUTOFF
    return DecisionJudgeRun(verdicts, asked, cached, blank, unanswered, refused)


def recorded_verdicts(items: Sequence[JudgeItem], cache: ReplayCache) -> JudgeRun:
    """The judge's recorded answers on the items, asking nothing: what the eval gate and the
    report read. An item without an answer is counted in `unanswered`, and the rest are read."""
    version = decision_rubric_version()
    verdicts: dict[str, bool] = {}
    cached = blank = unanswered = 0
    for item in items:
        if not item.evidence:
            verdicts[item.item_id] = False
            blank += 1
            continue
        hit = cache.get(DECISION_MODEL, decision_key(item, version))
        if hit is None:
            unanswered += 1
            continue
        verdicts[item.item_id] = float(json.loads(hit.text)[QUESTION]) >= YES_CUTOFF
        cached += 1
    return JudgeRun(verdicts, 0, cached, blank, unanswered)


@dataclass(frozen=True)
class DecisionJudge:
    """The nightly online judge on Decision 1 (ADR-025): live, nothing cached across nights."""

    decider: Decider
    model_id: str = DECISION_MODEL

    def __call__(
        self, items: Sequence[JudgeItem], *, stop: Callable[[], bool] | None = None
    ) -> DecisionJudgeRun:
        return decision_judge(items, self.decider, stop=stop)


@dataclass(frozen=True)
class JudgeTestResult:
    n: int  # sure items both judges answered
    unsure: int  # labels Seif marked unsure: left out
    left_out: int  # sure labels one of the judges never answered
    decision_agreement: float
    gemma_agreement: float
    paired: PairedDifference  # a = Decision 1, b = Gemma
    switch: bool
    rubric_version: str  # rubric-decision's
    per_kind: dict[str, tuple[float, float, int]]  # kind -> (Decision 1's, Gemma's, items)
    seif_supported: int = 0  # of n


def _agreement(hits: NDArray[np.bool_]) -> Callable[[NDArray[np.intp]], float]:
    def score(rows: NDArray[np.intp]) -> float:
        return float(hits[rows].mean())

    return score


def judge_test(
    labels: Mapping[str, JudgeLabel], gemma: Mapping[str, bool], decision: Mapping[str, bool]
) -> JudgeTestResult:
    """Raw agreement with Seif's sure labels, on the items both judges answered, and the paired
    bootstrap interval of the difference (Decision 1 minus Gemma)."""
    # The gold-set test runs on Seif's machine; these modules import pandas.
    from patchpulse.labeling.bakeoff import PairedDifference
    from patchpulse.labeling.decision_bakeoff import switches

    sure = {i: lab for i, lab in sorted(labels.items()) if not lab.unsure}
    both = [i for i in sure if i in gemma and i in decision]
    if not both:
        raise ValueError("no sure item judged by both Decision 1 and Gemma")
    truth = np.array([sure[i].label for i in both], dtype=bool)
    decision_hits = np.array([decision[i] for i in both], dtype=bool) == truth
    gemma_hits = np.array([gemma[i] for i in both], dtype=bool) == truth
    decision_agreement = float(decision_hits.mean())
    gemma_agreement = float(gemma_hits.mean())
    low, high = paired_bootstrap_ci(
        _agreement(decision_hits),
        _agreement(gemma_hits),
        len(both),
        samples=SAMPLES,
        seed=EVAL_SEED,
    )
    paired = PairedDifference(
        DECISION_MODEL, GEMMA, decision_agreement - gemma_agreement, low, high
    )
    per_kind: dict[str, tuple[float, float, int]] = {}
    for kind in KINDS:
        rows = [k for k, i in enumerate(both) if sure[i].kind == kind]
        if rows:
            per_kind[kind] = (
                float(decision_hits[rows].mean()),
                float(gemma_hits[rows].mean()),
                len(rows),
            )
    return JudgeTestResult(
        n=len(both),
        unsure=sum(lab.unsure for lab in labels.values()),
        left_out=len(sure) - len(both),
        decision_agreement=decision_agreement,
        gemma_agreement=gemma_agreement,
        paired=paired,
        switch=switches(paired),
        rubric_version=decision_rubric_version(),
        per_kind=per_kind,
        seif_supported=int(truth.sum()),
    )


def _share(value: float) -> str:
    return f"{100 * value:.1f}%"


def render_judge_test(result: JudgeTestResult) -> str:
    """reports/evals/decision-judge.md: numbers only, with the rule."""
    from patchpulse.labeling.decision_bakeoff import RULE  # imports pandas, as judge_test says

    pair = result.paired
    verdict = (
        "**Switch**: the interval doesn't lie entirely below 0."
        if result.switch
        else "**Stay**: the interval lies entirely below 0."
    )
    lines = [
        "# Decision 1 against Gemma as judge: Seif's calibration labels",
        "",
        f"Decision 1 (`{DECISION_MODEL}`) answers each item as one yes/no question under "
        f"rubric-decision `{result.rubric_version}`: supported at a probability of at least "
        f"{YES_CUTOFF}. Gemma's verdicts are its cached answers under rubric v2 "
        f"(`{rubric_version()}`); it was asked nothing. The measure is raw agreement with Seif's "
        "sure labels, on the items both judges answered.",
        "",
        f"Rule fixed before the run (ADR-025): {RULE} Here the measure is raw agreement, with a "
        f"paired bootstrap over items (seed {EVAL_SEED}, {SAMPLES} samples).",
        "",
        "| Judge | Agreement | Items |",
        "|---|---|---|",
        f"| {DECISION_MODEL} | {_share(result.decision_agreement)} | {result.n} |",
        f"| {GEMMA} | {_share(result.gemma_agreement)} | {result.n} |",
        "",
        "## By question (reported only: it decides nothing)",
        "",
        f"| Question | Items | {DECISION_MODEL} | {GEMMA} |",
        "|---|---|---|---|",
    ]
    for kind, (decision_share, gemma_share, n) in result.per_kind.items():
        lines.append(
            f"| {QUESTION_NAMES[kind]} | {n} | {_share(decision_share)} | {_share(gemma_share)} |"
        )
    lines += [
        "",
        "## Paired difference in agreement",
        "",
        "| Pair | Difference | 95% CI |",
        "|---|---|---|",
        f"| {pair.a} minus {pair.b} | {100 * pair.difference:+.1f} points | "
        f"{100 * pair.low:+.1f} to {100 * pair.high:+.1f} |",
        "",
        verdict,
        "",
        f"Seif labelled {result.seif_supported} of the {result.n} items supported, so this test "
        "only catches a large failure (ADR-025). Unsure labels, left out: "
        f"{result.unsure}. Sure labels one judge never answered, left out: {result.left_out}.",
        "",
    ]
    return "\n".join(lines)
