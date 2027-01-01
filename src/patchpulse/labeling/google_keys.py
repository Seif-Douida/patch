"""The Google keys for bulk work on Seif's machine: the project's, and Seif's four extra ones
(KEY_PROJECT1 to KEY_PROJECT4 in .env, never in Azure). Quotas are per Google project, so each key
has its own limiter and its own day count in the data folder. The limit on requests that look alike
is one for all of them (measured on 26 Dec 2026), so they share its pace: more keys give more
answers a day, not more a minute."""

from __future__ import annotations

import httpx2
from pydantic import SecretStr

from patchpulse.config import LabSettings, SettingsError
from patchpulse.labeling.decisions import DecisionClient
from patchpulse.labeling.limits import USAGE_FILE, RequestLimiter
from patchpulse.labeling.teachers import ModelConfig


def _named(settings: LabSettings) -> list[tuple[str, str, SecretStr | None]]:
    """(name in .env, day-count file, key) of every key, the project's own first."""
    return [
        ("PP_GEMINI_API_KEY", USAGE_FILE, settings.gemini_api_key),
        ("KEY_PROJECT1", "gemini_usage_project1.json", settings.key_project1),
        ("KEY_PROJECT2", "gemini_usage_project2.json", settings.key_project2),
        ("KEY_PROJECT3", "gemini_usage_project3.json", settings.key_project3),
        ("KEY_PROJECT4", "gemini_usage_project4.json", settings.key_project4),
    ]


def google_keys(settings: LabSettings) -> list[tuple[str, str]]:
    """(day-count file, key) for each different key: two names for one key are one project."""
    if settings.gemini_api_key is None:
        raise SettingsError("missing or invalid settings: PP_GEMINI_API_KEY")
    found: dict[str, str] = {}
    for _, file, secret in _named(settings):
        if secret is not None and secret.get_secret_value():
            found.setdefault(secret.get_secret_value(), file)
    return [(file, key) for key, file in found.items()]


def one_key(settings: LabSettings, number: int) -> tuple[str, str]:
    """(day-count file, key) of one key: 0 is the project's own, 1 to 4 are KEY_PROJECT1 to 4."""
    name, _, secret = _named(settings)[number]
    if secret is None or not secret.get_secret_value():
        raise SettingsError(f"missing or invalid settings: {name}")
    wanted = secret.get_secret_value()
    return next(
        (file, wanted)
        for _, file, other in _named(settings)
        if other is not None and other.get_secret_value() == wanted
    )


def decision_clients(settings: LabSettings, model: ModelConfig) -> list[DecisionClient]:
    """One client a key, each with its share of the pace Google accepts from all of them."""
    keys = google_keys(settings)
    if model.similar_per_minute is not None:
        share = max(1, model.similar_per_minute // len(keys))
        model = model.model_copy(update={"similar_per_minute": share})
    return [
        DecisionClient(
            key,
            httpx2.Client(),
            RequestLimiter(model, state_path=settings.data_dir / file),
            model,
        )
        for file, key in keys
    ]
