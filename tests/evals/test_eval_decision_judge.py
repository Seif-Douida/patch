"""The Decision judge (Decision 1 plan Task 4): one yes/no question an item, rubric-decision."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import httpx2
import pandas as pd
import pytest

from patchpulse.agent.llm_cache import ReplayCache
from patchpulse.agent.untrusted import DATA_NOT_INSTRUCTIONS
from patchpulse.evals import cli
from patchpulse.evals.decision_judge import (
    DECISION_RUBRIC_PATH,
    GEMMA_JUDGE_CHAIN,
    decision_input,
    decision_judge,
    decision_rubric_version,
    judge_test,
    recorded_verdicts,
    render_judge_test,
    rubric_sections,
    why_no_verdict,
)
from patchpulse.evals.judge import RUBRIC_PATH, CalibrationSample, JudgeItem, JudgeLabel
from patchpulse.evals.judge_audit import export_audit
from patchpulse.labeling.decisions import (
    DecisionAnswer,
    DecisionError,
    DecisionUnavailableError,
)
from patchpulse.labeling.teachers import MODELS_FILE, load_model_config

REPO = Path(__file__).resolve().parents[2]


class FakeDecider:
    """Answers `p` for `supported`; raises unavailable on the `down_on`th request."""

    def __init__(self, p: float = 0.9, *, down_on: int | None = None) -> None:
        self.p = p
        self.down_on = down_on
        self.calls: list[tuple[str, dict[str, str]]] = []

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.calls.append((input_text, dict(questions)))
        if len(self.calls) == self.down_on:
            raise DecisionUnavailableError(503, "overloaded")
        return DecisionAnswer({"supported": self.p}, input_tokens=500)


def item(
    n: int,
    kind: str = "citation",
    *,
    evidence: str = "It crashes every time.",
    claim: str = "Players report crashes.",
) -> JudgeItem:
    suffix = f"r{n}" if kind == "citation" else "figure"
    return JudgeItem(f"main/case-{n}/c1/{suffix}", kind, claim, evidence, True)  # type: ignore[arg-type]


def test_one_question_with_its_kinds_section() -> None:
    decider = FakeDecider()

    decision_judge([item(1), item(2, "figure", evidence='{"value":1}')], decider)

    (citation_input, citation), (figure_input, figure) = decider.calls
    sections = rubric_sections()
    assert citation == {"supported": sections["citation"]}
    assert figure == {"supported": sections["figure"]}
    assert "<review>It crashes every time.</review>" in citation_input
    assert '<figure>{"value":1}</figure>' in figure_input


def test_input_escapes_and_has_no_question_line() -> None:
    text = decision_input(item(1, claim="Players say <b>it</b> crashes"))

    assert text.startswith(DATA_NOT_INSTRUCTIONS)
    assert "<claim>Players say &lt;b>it&lt;/b> crashes</claim>" in text
    assert "<b>" not in text
    assert "Question" not in text
    assert "Question" not in decision_input(item(2, "figure", evidence="{}"))


def test_blank_evidence_is_unsupported_without_asking() -> None:
    decider = FakeDecider()

    run = decision_judge([item(1, evidence="")], decider)

    assert run.verdicts == {item(1).item_id: False}
    assert (run.blank, run.asked) == (1, 0)
    assert decider.calls == []


def test_cutoff_half_is_supported() -> None:
    assert decision_judge([item(1)], FakeDecider(0.5)).verdicts == {item(1).item_id: True}
    assert decision_judge([item(1)], FakeDecider(0.49)).verdicts == {item(1).item_id: False}


def test_recorded_verdicts_ask_nothing_and_pass_over_a_missing_one(tmp_path: Path) -> None:
    """What the gate replays: one item without an answer never hides the ones after it."""
    cache = ReplayCache(tmp_path / "answers.sqlite", "fill")
    one, two, three, four = (item(n, claim=f"Claim {n}.") for n in range(1, 5))  # the key's text
    blank = item(5, evidence="")
    decision_judge([one, three], FakeDecider(0.9), cache=cache)
    decision_judge([four], FakeDecider(0.1), cache=cache)

    run = recorded_verdicts([one, two, three, four, blank], cache)

    assert run.verdicts == {
        one.item_id: True,
        three.item_id: True,
        four.item_id: False,
        blank.item_id: False,
    }
    assert (run.asked, run.cached, run.blank, run.unanswered) == (0, 3, 1, 1)


def test_outage_leaves_the_rest_unanswered() -> None:
    items = [item(n) for n in range(1, 5)]

    run = decision_judge(items, FakeDecider(down_on=2))

    assert run.unanswered == 3
    assert run.verdicts == {item(1).item_id: True}
    assert run.asked == 1


def test_stop_leaves_the_rest_unanswered() -> None:
    asked = iter([False, True])

    run = decision_judge([item(1), item(2), item(3)], FakeDecider(), stop=lambda: next(asked))

    assert (len(run.verdicts), run.unanswered) == (1, 2)


def test_cached_rerun_asks_nothing(tmp_path: Path) -> None:
    cache = ReplayCache(tmp_path / "answers.sqlite", "fill")
    items = [item(1), item(2, "figure", evidence="{}")]
    first = decision_judge(items, FakeDecider(0.8), cache=cache)
    again = FakeDecider(0.1)

    second = decision_judge(items, again, cache=cache)

    assert again.calls == []
    assert second.verdicts == first.verdicts
    assert (first.asked, second.asked, second.cached) == (2, 0, 2)


def label(kind: str, supported: bool, *, unsure: bool = False) -> JudgeLabel:
    return JudgeLabel(kind, supported, unsure, "7ded697")  # type: ignore[arg-type]


def test_judge_test_pairs_only_sure_items_both_judged() -> None:
    # i1-i6 citation, i7-i10 figure; Seif: supported but for i9 and i10.
    labels = {f"i{n}": label("citation" if n <= 6 else "figure", n <= 8) for n in range(1, 11)}
    labels |= {
        "u1": label("citation", True, unsure=True),
        "u2": label("figure", False, unsure=True),
    }
    labels["i11"] = label("citation", True)  # sure, but Decision 1 never judged it
    gemma = {f"i{n}": True for n in range(1, 12)} | {"u1": True, "u2": True}
    decision = {f"i{n}": n != 9 for n in range(1, 11)} | {"u1": False, "u2": False}

    result = judge_test(labels, gemma, decision)

    assert (result.n, result.unsure, result.left_out) == (10, 2, 1)
    assert result.gemma_agreement == pytest.approx(0.8)  # wrong on i9 and i10
    assert result.decision_agreement == pytest.approx(0.9)  # wrong on i10
    assert result.paired.difference == pytest.approx(0.1)
    assert result.per_kind["citation"] == pytest.approx((1.0, 1.0, 6))
    assert result.per_kind["figure"] == pytest.approx((0.75, 0.5, 4))
    assert result.rubric_version == decision_rubric_version()
    report = render_judge_test(result)
    assert "i1" not in report.replace("i10", "")
    assert "main/" not in report
    assert "**Switch**" in report


def test_judge_switch_uses_the_shared_rule() -> None:
    labels = {f"i{n}": label("citation", n % 2 == 0) for n in range(1, 21)}
    right = {i: lab.label for i, lab in labels.items()}
    wrong = {i: not lab.label for i, lab in labels.items()}

    worse = judge_test(labels, gemma=right, decision=wrong)
    same = judge_test(labels, gemma=right, decision=right)

    assert worse.paired.high < 0
    assert not worse.switch
    assert (same.paired.low, same.paired.high) == (0.0, 0.0)
    assert same.switch
    assert "**Stay**" in render_judge_test(worse)


def test_judge_test_needs_an_item_both_judged() -> None:
    with pytest.raises(ValueError, match="no sure item"):
        judge_test({"i1": label("citation", True)}, gemma={"i1": True}, decision={})


def test_rubric_decision_keeps_v2_wording() -> None:
    sections = rubric_sections()
    text = DECISION_RUBRIC_PATH.read_text(encoding="utf-8")

    assert set(sections) == {"citation", "figure"}
    assert "Sarcasm isn't support for its literal meaning" in sections["citation"]
    assert "Judge only what the cited figure shows" in sections["figure"]
    assert all(section.startswith("Answer yes when") for section in sections.values())
    assert "Each request asks one of two questions" not in text
    assert '"reason"' not in text
    assert len(decision_rubric_version()) == 12


def test_gemma_chain_is_the_configured_judge() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    assert config.judge is not None
    assert tuple(config.judge.chain) == GEMMA_JUDGE_CHAIN


def evals_lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Both rubrics and Seif's labels for items 1 and 3; returns the HTTP requests attempted."""
    for name in list(os.environ):
        if name.startswith("PP_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "evals" / "judge").mkdir(parents=True)
    for path in (RUBRIC_PATH, DECISION_RUBRIC_PATH):
        shutil.copy(REPO / path, tmp_path / path)
    labelled = [item(1), item(3, "figure", evidence="{}")]
    pd.DataFrame(
        {
            "item_id": [i.item_id for i in labelled],
            "kind": [i.kind for i in labelled],
            "label": ["1", "0"],
            "unsure": ["False", "False"],
            "rubric_version": ["7ded697", "7ded697"],
        }
    ).to_csv(tmp_path / "evals" / "judge" / "labels_seif.csv", index=False)
    export_audit(CalibrationSample(tuple(labelled), {}))  # the claims as Seif read them
    monkeypatch.setattr(cli, "_main_items", lambda: [*labelled, item(2)])
    requests: list[object] = []
    monkeypatch.setattr(httpx2.Client, "send", lambda *args, **kwargs: requests.append(args))
    return requests


def test_decision_judge_check_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = evals_lab(tmp_path, monkeypatch)

    assert cli.main(["decision-judge", "--check"]) == 0

    out = capsys.readouterr().out
    assert decision_rubric_version() in out
    assert "labelled items in the main arm: 2 of 2" in out
    assert "Gemma's cached verdicts: 0 of 2" in out
    assert "gemini-decision-1: 0 of 2 cached, 2 requests to make" in out
    assert requests == []


def test_a_claim_recorded_again_loses_its_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    evals_lab(tmp_path, monkeypatch)
    again = [replace(item(1), claim_text="another claim"), item(3, "figure", evidence="{}")]
    monkeypatch.setattr(cli, "_main_items", lambda: again)

    assert cli.main(["decision-judge", "--check"]) == 0

    assert "labelled items in the main arm: 1 of 2" in capsys.readouterr().out


def test_decision_judge_needs_the_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = evals_lab(tmp_path, monkeypatch)

    assert cli.main(["decision-judge"]) == 2

    assert "PP_GEMINI_API_KEY" in capsys.readouterr().err
    assert requests == []


# Recorded in ADR-025 part 1 before the first request: a changed rubric needs a new ADR entry.
RUBRIC_DECISION_ADR_025 = "6a6b6bfb6fb9"


def test_rubric_decision_is_frozen_as_adr_025_records() -> None:
    assert decision_rubric_version() == RUBRIC_DECISION_ADR_025


class Refusing(FakeDecider):
    """Refuses the `nth` request with `error`."""

    def __init__(self, nth: int, error: Exception) -> None:
        super().__init__()
        self.nth = nth
        self.error = error

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        answer = super().decide(input_text, questions)
        if len(self.calls) == self.nth:
            raise self.error
        return answer


def test_a_content_blocked_item_is_left_out_not_unanswered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    blocked = DecisionError(400, "safety: SECRET-GOOGLE-MESSAGE", code="safety")
    items = [item(n) for n in range(1, 5)]

    run = decision_judge(items, Refusing(2, blocked))

    assert run.unanswered == 0
    assert run.refused == {item(2).item_id: "safety"}
    assert sorted(run.verdicts) == sorted(item(n).item_id for n in (1, 3, 4))
    assert why_no_verdict(run) is None
    assert item(2).item_id in caplog.text
    assert "SECRET-GOOGLE-MESSAGE" not in caplog.text


def test_another_refusal_or_a_stop_gives_no_verdict() -> None:
    malformed = DecisionError(200, "the answer isn't JSON", code="malformed_answer")
    items = [item(n) for n in range(1, 5)]

    refused = decision_judge(items, Refusing(2, malformed))
    stopped = decision_judge(items, FakeDecider(down_on=2))

    assert refused.unanswered == 0
    reason = why_no_verdict(refused)
    assert reason is not None
    assert "malformed_answer" in reason
    assert why_no_verdict(stopped) is not None
