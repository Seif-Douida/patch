"""The teacher candidates in config/models.yaml (plan Task 7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchpulse.labeling.teachers import MODELS_FILE, ModelConfigError, load_model_config

REPO = Path(__file__).resolve().parents[2]

VALID = """
candidates:
  gemma-big:
    id: gemma-4-31b-it
    rpm: 30
    tpm: 16000
    rpd: 14400
    json_mode: false
    system_instruction: false
    use_fraction: 0.5
teacher: null
"""


def test_model_config_loads(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(VALID, encoding="utf-8")

    config = load_model_config(path)

    model = config.candidates["gemma-big"]
    assert (model.id, model.rpm, model.tpm, model.rpd) == ("gemma-4-31b-it", 30, 16000, 14400)
    assert model.use_fraction == 0.5
    assert config.teacher is None


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (("rpm: 30", "rpm: 0"), "rpm"),
        (("use_fraction: 0.5", "use_fraction: 1.5"), "use_fraction"),
        (("json_mode: false", "json_mode: false\n    temperature: 1"), "temperature"),
        (("teacher: null", "teacher: gemma-small"), "teacher"),
    ],
)
def test_model_config_rejects_bad_values(
    tmp_path: Path, change: tuple[str, str], problem: str
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(VALID.replace(*change), encoding="utf-8")

    with pytest.raises(ModelConfigError, match=problem):
        load_model_config(path)


def test_repo_models_config_is_valid() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    lite = {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}
    assert {"gemma-4-31b", "gemma-4-26b-a4b"} | lite <= set(config.candidates)
    # Phase 5: the agent's Flash Lite models use their whole quota; Gemma keeps half.
    for name, model in config.candidates.items():
        if model.provider == "gemini":
            assert model.use_fraction == (1.0 if name in lite else 0.5), name
    assert config.agent is not None
    assert config.agent.chain == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    flash_lite = config.candidates["gemini-3.1-flash-lite"]
    assert (flash_lite.rpm, flash_lite.tpm, flash_lite.rpd) == (15, 250_000, 500)


SERVER = """
candidates:
  google-31b:
    id: gemma-4-31b-it
    rpm: 30
    tpm: 16000
    rpd: 14400
    json_mode: true
    system_instruction: true
    use_fraction: 0.5
  server-31b:
    provider: openai_compat
    id: gemma-4-31b-it
    json_mode: true
    system_instruction: true
teacher: server-31b
"""


def test_a_self_hosted_model_needs_no_rate_limits_and_caches_under_its_own_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(SERVER, encoding="utf-8")

    config = load_model_config(path)

    google, server = config.candidates["google-31b"], config.candidates["server-31b"]
    assert (google.provider, server.provider) == ("gemini", "openai_compat")
    assert server.rpm is None
    assert google.cache_name == "gemma-4-31b-it"
    # The same model id on another server must never share Google's cached labels.
    assert server.cache_name == "openai_compat/gemma-4-31b-it"


def test_a_gemini_model_still_needs_its_free_tier_limits(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(VALID.replace("    rpd: 14400\n", ""), encoding="utf-8")

    with pytest.raises(ModelConfigError, match="rpd"):
        load_model_config(path)


JUDGED = """
candidates:
  flash:
    id: gemini-3.5-flash-lite
    rpm: 15
    tpm: 250000
    rpd: 500
    json_mode: true
    system_instruction: true
  gemma:
    id: gemma-4-31b-it
    rpm: 30
    tpm: 16000
    rpd: 14400
    json_mode: true
    system_instruction: true
  server-flash:
    provider: openai_compat
    id: gemini-3.5-flash-lite
    json_mode: true
    system_instruction: true
agent:
  chain: [flash]
judge:
  chain: [gemma]
"""


@pytest.mark.parametrize("judge", ["flash", "server-flash"])
def test_the_judge_differs_from_the_agent(tmp_path: Path, judge: str) -> None:
    """Spec §10.7: the judge is a different model, under any name or provider."""
    path = tmp_path / "models.yaml"
    path.write_text(JUDGED.replace("chain: [gemma]", f"chain: [gemma, {judge}]"), "utf-8")

    with pytest.raises(ModelConfigError, match=r"judge model .* the agent's models"):
        load_model_config(path)


def test_a_judge_chain_names_candidates_only(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(JUDGED.replace("chain: [gemma]", "chain: [gemma-9]"), encoding="utf-8")

    with pytest.raises(ModelConfigError, match=r"judge model 'gemma-9' is not a candidate"):
        load_model_config(path)


def test_the_models_file_has_a_judge() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    assert config.judge is not None
    assert config.judge.chain == ["selfhosted-gemma-4-31b", "gemma-4-31b"]
    assert config.candidates["gemma-4-31b"].id == "gemma-4-31b-it"


def test_decisions_model_needs_limits(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    decisions = VALID.replace("    id: gemma-4-31b-it\n", "    provider: decisions\n    id: d\n")
    path.write_text(decisions.replace("    rpd: 14400\n", ""), encoding="utf-8")

    with pytest.raises(ModelConfigError, match="rpd"):
        load_model_config(path)


def test_repo_config_has_decision_candidate() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    decision = config.candidates["gemini-decision-1"]
    assert (decision.provider, decision.id) == ("decisions", "gemini-decision-1")
    assert (decision.rpm, decision.tpm, decision.rpd) == (200, 50_000, 10_000)
    assert decision.use_fraction == 1.0
    assert config.agent is not None
    assert config.judge is not None
    assert "gemini-decision-1" not in config.agent.chain + config.judge.chain


def test_repo_config_decision_2_leaves_a_tenth_of_each_projects_quota() -> None:
    """Topics v2: the extra keys belong to Seif's other projects, which keep using them."""
    decision = load_model_config(REPO / MODELS_FILE).candidates["gemini-decision-2"]

    assert (decision.provider, decision.id) == ("decisions", "gemini-decision-2")
    assert (decision.rpm, decision.tpm, decision.rpd) == (200, 50_000, 10_000)
    assert decision.share(decision.rpd) == 9_000
    assert decision.even_pace  # Google refuses its bursts of near-identical requests
    assert decision.similar_per_minute == 50  # over every key: what it accepted for hours


def test_a_spotcheck_labeller_must_be_a_candidate(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(VALID + "spotcheck:\n  labeller: gemma-9\n", encoding="utf-8")

    with pytest.raises(ModelConfigError, match=r"spot-check labeller 'gemma-9' is not a candidate"):
        load_model_config(path)


def test_a_spotcheck_labeller_must_be_a_decision_model(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(JUDGED + "spotcheck:\n  labeller: gemma\n", encoding="utf-8")

    with pytest.raises(ModelConfigError, match="must be a Decision model"):
        load_model_config(path)


def test_repo_config_spotcheck_labeller_is_the_training_labels_teacher() -> None:
    config = load_model_config(REPO / MODELS_FILE)

    assert config.spotcheck is not None
    assert config.spotcheck.labeller == "gemini-decision-2"


@pytest.mark.parametrize("judge", ["flash", "server-flash"])
def test_the_online_judge_differs_from_the_agent(tmp_path: Path, judge: str) -> None:
    """ADR-025: the nightly judge has its own chain, and spec §10.7 holds for it too."""
    path = tmp_path / "models.yaml"
    path.write_text(JUDGED + f"online_judge:\n  chain: [gemma, {judge}]\n", "utf-8")

    with pytest.raises(ModelConfigError, match=r"judge model .* the agent's models"):
        load_model_config(path)


def test_an_online_judge_chain_names_candidates_only(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(JUDGED + "online_judge:\n  chain: [gemma-9]\n", "utf-8")

    with pytest.raises(ModelConfigError, match=r"judge model 'gemma-9' is not a candidate"):
        load_model_config(path)
