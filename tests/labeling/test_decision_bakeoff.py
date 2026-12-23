"""The labeller's gold-set test (Decision 1 plan Task 3): Decision 1 against cached Gemma."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pytest

from patchpulse.labeling.bakeoff import (
    BAKEOFF_SEED,
    PairedDifference,
    aspect_matrix,
    macro_f1_scorer,
)
from patchpulse.labeling.cache import LabelCache
from patchpulse.labeling.decision_bakeoff import (
    BASELINES,
    DECISION_CACHE_NAME,
    RULE,
    SMOKE_REVIEW,
    DecisionTestResult,
    log_decision_test,
    pick_baseline,
    render_decision_report,
    run_decision_test,
    switches,
    why_no_verdict,
)
from patchpulse.labeling.decision_labeller import (
    DECISION_MODEL,
    DecisionLabeller,
    decision_prompt_hash,
    load_decision_prompt,
)
from patchpulse.labeling.decisions import (
    DecisionAnswer,
    DecisionError,
    DecisionUnavailableError,
)
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import ReviewIn, prompt_hash
from patchpulse.labeling.teachers import MODELS_FILE, ModelConfig, load_model_config
from patchpulse.models.metrics import macro_f1, paired_bootstrap_ci

REPO = Path(__file__).resolve().parents[2]
SELF_HOSTED = ModelConfig(
    provider="openai_compat", id="gemma-4-31b-it", json_mode=True, system_instruction=True
)
GOOGLE = ModelConfig(
    id="gemma-4-31b-it",
    rpm=30,
    tpm=16_000,
    rpd=14_400,
    json_mode=True,
    system_instruction=True,
    use_fraction=0.5,
)
CANDIDATES = {"selfhosted-gemma-4-31b": SELF_HOSTED, "gemma-4-31b": GOOGLE}
WHEN = datetime(2026, 12, 6, tzinfo=UTC)
SAMPLES = 200

Labels = Mapping[int, frozenset[str]]


def dev_set(n: int = 40) -> tuple[list[ReviewIn], dict[int, frozenset[str]], dict[int, str]]:
    """Every aspect has gold positives, so a perfect labeller scores a macro-F1 of 1.0."""
    reviews = [ReviewIn(i, "Game", False, f"review {i} SENTINEL-D1-{i}") for i in range(1, n + 1)]
    gold = {i: frozenset({V1_ASPECTS[i % len(V1_ASPECTS)]}) for i in range(1, n + 1)}
    languages = {i: "english" if i % 2 else "schinese" for i in range(1, n + 1)}
    return reviews, gold, languages


def worse(gold: Labels) -> dict[int, frozenset[str]]:
    return {i: frozenset() if i % 5 == 0 else labels for i, labels in gold.items()}


class Oracle:
    """Says yes (0.9) to `labels[id]`, the id read from the review text; raises `errors[id]`."""

    def __init__(self, labels: Labels, errors: Mapping[int, Exception] | None = None) -> None:
        self.labels = labels
        self.errors = dict(errors or {})
        self.calls: list[int] = []

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        item = json.loads(input_text[input_text.rindex("{") :])
        review_id = int(item["text"].split()[1])
        self.calls.append(review_id)
        if review_id in self.errors:
            raise self.errors[review_id]
        yes = self.labels[review_id]
        return DecisionAnswer({code: 0.9 if code in yes else 0.05 for code in questions}, 1_200)


def cache_baseline(cache: LabelCache, labels: Labels, config: ModelConfig) -> None:
    cache.put_many(labels, model=config.cache_name, prompt_hash=prompt_hash(), created_at=WHEN)


def run(
    cache: LabelCache,
    oracle: Oracle,
    reviews: list[ReviewIn],
    gold: Labels,
    languages: Mapping[int, str],
    baseline: str = "selfhosted-gemma-4-31b",
) -> DecisionTestResult:
    return run_decision_test(
        reviews,
        gold,
        labeller=DecisionLabeller(oracle),
        cache=cache,
        baseline=baseline,
        baseline_config=CANDIDATES[baseline],
        languages=languages,
        samples=SAMPLES,
    )


def pair(low: float, high: float) -> PairedDifference:
    return PairedDifference(DECISION_MODEL, "selfhosted-gemma-4-31b", (low + high) / 2, low, high)


def test_switches_unless_entirely_below_zero() -> None:
    assert not switches(pair(-0.05, -0.001))
    assert switches(pair(-0.05, 0.0))
    assert switches(pair(-0.02, 0.03))
    assert switches(pair(0.01, 0.04))


def test_pick_baseline_prefers_self_hosted_then_google(tmp_path: Path) -> None:
    reviews, gold, _ = dev_set(10)
    ids = [review.review_id for review in reviews]
    short = {i: labels for i, labels in gold.items() if i != 7}

    both = LabelCache(tmp_path / "both.sqlite")
    cache_baseline(both, gold, SELF_HOSTED)
    cache_baseline(both, gold, GOOGLE)
    one_short = LabelCache(tmp_path / "one-short.sqlite")
    cache_baseline(one_short, short, SELF_HOSTED)
    cache_baseline(one_short, gold, GOOGLE)
    neither = LabelCache(tmp_path / "neither.sqlite")
    cache_baseline(neither, short, SELF_HOSTED)
    cache_baseline(neither, short, GOOGLE)
    other_prompt = LabelCache(tmp_path / "other-prompt.sqlite")
    other_prompt.put_many(gold, model=SELF_HOSTED.cache_name, prompt_hash="0" * 64, created_at=WHEN)

    assert BASELINES == ("selfhosted-gemma-4-31b", "gemma-4-31b")
    assert pick_baseline(both, ids, CANDIDATES) == "selfhosted-gemma-4-31b"
    assert pick_baseline(one_short, ids, CANDIDATES) == "gemma-4-31b"
    assert pick_baseline(neither, ids, CANDIDATES) is None
    assert pick_baseline(other_prompt, ids, CANDIDATES) is None


def test_baseline_is_never_asked(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    ids = [review.review_id for review in reviews]
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, worse(gold), SELF_HOSTED)
    oracle = Oracle(gold)

    result = run(cache, oracle, reviews, gold, languages)

    # The baseline has no client: the only requests are Decision 1's, one a review.
    assert sorted(oracle.calls) == ids
    assert result.baseline.name == "selfhosted-gemma-4-31b"
    assert cache.get_many(ids, model=SELF_HOSTED.cache_name, prompt_hash=prompt_hash()) == worse(
        gold
    )
    decision = cache.get_many(ids, model=DECISION_CACHE_NAME, prompt_hash=decision_prompt_hash())
    assert decision == gold


def test_scores_match_bakeoff_metrics(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    ids = [review.review_id for review in reviews]
    cache = LabelCache(tmp_path / "cache.sqlite")
    baseline = worse(gold)
    cache_baseline(cache, baseline, SELF_HOSTED)

    result = run(cache, Oracle(gold), reviews, gold, languages)

    truth = aspect_matrix([gold[i] for i in ids])
    predicted = aspect_matrix([baseline[i] for i in ids])
    assert result.decision.macro_f1 == 1.0
    assert result.baseline.macro_f1 == pytest.approx(macro_f1(truth, predicted))
    assert result.paired.difference == pytest.approx(1.0 - result.baseline.macro_f1)
    assert (result.paired.a, result.paired.b) == (DECISION_MODEL, "selfhosted-gemma-4-31b")
    assert (result.paired.low, result.paired.high) == paired_bootstrap_ci(
        macro_f1_scorer(truth, truth),
        macro_f1_scorer(truth, predicted),
        len(ids),
        samples=SAMPLES,
        seed=BAKEOFF_SEED,
    )
    assert result.switch
    assert (result.prompt_hash, result.baseline_prompt_hash) == (
        decision_prompt_hash(),
        prompt_hash(),
    )
    english = [i for i in ids if languages[i] == "english"]
    english_truth = aspect_matrix([gold[i] for i in english])
    english_baseline = aspect_matrix([baseline[i] for i in english])
    n, decision_f1, baseline_f1 = result.by_language["english"]
    assert n == len(english)
    assert decision_f1 == pytest.approx(macro_f1(english_truth, english_truth))
    assert baseline_f1 == pytest.approx(macro_f1(english_truth, english_baseline))


def test_missing_labels_score_as_no_aspect(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    ids = [review.review_id for review in reviews]
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, gold, SELF_HOSTED)
    blocked = Oracle(gold, errors={3: DecisionError(400, "safety: The input was blocked.")})

    result = run(cache, blocked, reviews, gold, languages)

    assert (result.decision.labeled, result.decision.missing) == (len(ids) - 1, 1)
    predicted = aspect_matrix([frozenset() if i == 3 else gold[i] for i in ids])
    truth = aspect_matrix([gold[i] for i in ids])
    assert result.decision.macro_f1 == pytest.approx(macro_f1(truth, predicted))


def test_rerun_asks_nothing(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, worse(gold), SELF_HOSTED)
    first = run(cache, Oracle(gold), reviews, gold, languages)
    again = Oracle(gold)

    second = run(cache, again, reviews, gold, languages)

    assert again.calls == []
    assert second == first


def test_report_has_no_review_text(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, worse(gold), SELF_HOSTED)
    result = run(cache, Oracle(gold), reviews, gold, languages)

    report = render_decision_report(result)

    assert "SENTINEL" not in report
    assert "review 1 " not in report
    assert RULE in report
    assert "| performance |" in report
    assert "| english | 20 |" in report
    assert "**Switch**" in report


def test_decision_test_is_logged_to_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    reviews, gold, languages = dev_set()
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, worse(gold), SELF_HOSTED)
    result = run(cache, Oracle(gold), reviews, gold, languages)
    report = Path("reports/aspects/decision-bakeoff.md")
    report.parent.mkdir(parents=True)
    report.write_text(render_decision_report(result), encoding="utf-8")

    run_id = log_decision_test(result, report)

    logged = mlflow.get_run(run_id)
    assert logged.data.tags["decision"] == "switch"
    assert logged.data.params["dev_n"] == "40"
    assert logged.data.params["baseline"] == "selfhosted-gemma-4-31b"
    assert logged.data.metrics["decision.macro_f1"] == 1.0
    assert logged.data.metrics["difference_high"] == pytest.approx(result.paired.high)
    assert "baseline.f1.performance" in logged.data.metrics
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run_id)]
    assert artifacts == ["decision-bakeoff.md"]


def test_repo_config_names_the_test_models() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    assert config.candidates[DECISION_MODEL].cache_name == DECISION_CACHE_NAME
    assert set(BASELINES) <= set(config.candidates)
    assert SMOKE_REVIEW in load_decision_prompt()  # d1's first invented example


def test_refusals_are_counted_by_code_and_only_content_blocks_allow_a_verdict(
    tmp_path: Path,
) -> None:
    reviews, gold, languages = dev_set()
    caches = [LabelCache(tmp_path / f"cache-{n}.sqlite") for n in (1, 2)]
    for cache in caches:
        cache_baseline(cache, gold, SELF_HOSTED)
    blocked = DecisionError(400, "safety: blocked", code="safety")
    malformed = DecisionError(200, "the answer isn't JSON", code="malformed_answer")

    only_blocks = run(caches[0], Oracle(gold, errors={3: blocked}), reviews, gold, languages)
    rerun = run(caches[0], Oracle(gold), reviews, gold, languages)
    both = run(caches[1], Oracle(gold, errors={3: blocked, 5: malformed}), reviews, gold, languages)

    assert only_blocks.refused == {"safety": 1}
    assert why_no_verdict(only_blocks) is None
    assert rerun.refused == {}  # a refused review is never cached: the rerun asks it again
    assert rerun.decision.missing == 0
    assert both.refused == {"safety": 1, "malformed_answer": 1}
    reason = why_no_verdict(both)
    assert reason is not None
    assert "malformed_answer" in reason
    assert "1 review" in reason


def test_a_stopped_run_has_no_verdict(tmp_path: Path) -> None:
    reviews, gold, languages = dev_set()
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache_baseline(cache, gold, SELF_HOSTED)
    down = Oracle(gold, errors={2: DecisionUnavailableError(503, "overloaded")})

    result = run(cache, down, reviews, gold, languages)

    assert result.stopped_for_outage
    reason = why_no_verdict(result)
    assert reason is not None
    assert "Google stayed down" in reason
