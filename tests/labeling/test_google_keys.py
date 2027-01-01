"""The Google keys for bulk work: one client each, and one pace for all of them."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchpulse.config import LabSettings, SettingsError
from patchpulse.labeling.google_keys import decision_clients, google_keys, one_key
from patchpulse.labeling.teachers import ModelConfig, load_model_config

NAMES = ("PP_GEMINI_API_KEY", *(f"KEY_PROJECT{n}" for n in range(1, 5)))


def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *keys: str) -> LabSettings:
    monkeypatch.chdir(tmp_path)  # no .env here
    for name, key in zip(NAMES, [*keys, *[""] * len(NAMES)], strict=False):
        monkeypatch.setenv(name, key)
    return LabSettings()


def decision_2() -> ModelConfig:
    return load_model_config(
        Path(__file__).resolve().parents[2] / "config" / "models.yaml"
    ).candidates["gemini-decision-2"]


def test_every_different_key_counts_its_own_day(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    found = google_keys(settings(monkeypatch, tmp_path, "main", "one", "two", "main", "four"))

    assert [key for _, key in found] == ["main", "one", "two", "four"]
    assert len({file for file, _ in found}) == 4


def test_no_key_of_the_projects_own_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("PP_GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SettingsError, match="PP_GEMINI_API_KEY"):
        google_keys(LabSettings())


def test_one_key_comes_with_its_own_day_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    found = settings(monkeypatch, tmp_path, "main", "one", "", "main")

    assert one_key(found, 0) == ("gemini_usage.json", "main")
    assert one_key(found, 1) == ("gemini_usage_project1.json", "one")
    # The project's own key under a second name: the same Google project, so the same day.
    assert one_key(found, 3) == ("gemini_usage.json", "main")
    with pytest.raises(SettingsError, match="KEY_PROJECT2"):
        one_key(found, 2)


@pytest.mark.parametrize("keys", [1, 3, 5])
def test_the_keys_share_one_limit_on_similar_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keys: int
) -> None:
    # Google counts them together: five keys at once were refused as one (26 Dec 2026).
    model = decision_2()
    assert model.similar_per_minute is not None
    found = settings(monkeypatch, tmp_path, *[f"key-{n}" for n in range(keys)])

    clients = decision_clients(found, model)

    assert len(clients) == keys
    together = sum(client.limiter.requests_per_minute for client in clients)
    assert model.similar_per_minute * 0.9 <= together <= model.similar_per_minute
