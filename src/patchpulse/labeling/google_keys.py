"""The Google keys for bulk work on Seif's machine: the project's, and Seif's two extra ones
(KEY_PROJECT1 and KEY_PROJECT2 in .env, never in Azure). Limits are per Google project, so each key
has its own limiter and its own day count in the data folder."""

from __future__ import annotations

import httpx2

from patchpulse.config import LabSettings, SettingsError
from patchpulse.labeling.decisions import DecisionClient
from patchpulse.labeling.limits import USAGE_FILE, RequestLimiter
from patchpulse.labeling.teachers import ModelConfig


def google_keys(settings: LabSettings) -> list[tuple[str, str]]:
    """(day-count file, key) for each different key: two names for one key are one project."""
    if settings.gemini_api_key is None:
        raise SettingsError("missing or invalid settings: PP_GEMINI_API_KEY")
    named = [
        (USAGE_FILE, settings.gemini_api_key),
        ("gemini_usage_project1.json", settings.key_project1),
        ("gemini_usage_project2.json", settings.key_project2),
    ]
    found: dict[str, str] = {}
    for file, secret in named:
        if secret is not None and secret.get_secret_value():
            found.setdefault(secret.get_secret_value(), file)
    return [(file, key) for key, file in found.items()]


def decision_clients(settings: LabSettings, model: ModelConfig) -> list[DecisionClient]:
    """One client a key."""
    return [
        DecisionClient(
            key,
            httpx2.Client(),
            RequestLimiter(model, state_path=settings.data_dir / file),
            model,
        )
        for file, key in google_keys(settings)
    ]
