"""`patchpulse-ml topics`: topics v2's pilot and the Decision 2 test, on Seif's machine.

    topics draw     Draw the pilot's 500 reviews and write them in batches for the annotators.
    topics ask      Ask Decision 2 about the gold reviews (prompt d1) and the pilot (prompt d2), and
                    Decision 1 about gold test. Seif runs it: it sends reviews to Google's free
                    tier. A rerun asks only for what's missing. `--check` sends nothing and prints
                    what's left; `--smoke` sends one invented review with each key.
    topics report   Write both reports (reports/aspects/) once every answer and label is in.

`ask` uses the project's key and Seif's two extra ones (KEY_PROJECT1 and KEY_PROJECT2 in .env, never
in Azure). Limits are per Google project, so each key has its own limiter and its own day count, and
each stops at `use_fraction` of the daily limit. Everything printed is counts and scores.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import pandas as pd

from patchpulse.config import LabSettings, SettingsError
from patchpulse.labeling.decision_bakeoff import SMOKE_REVIEW
from patchpulse.labeling.decision_scores import SCORES_FILE, ScoreStore, score_reviews
from patchpulse.labeling.decisions import CONTENT_BLOCKS, DecisionClient
from patchpulse.labeling.gold import CLAUDE_LABELS_FILE, SAMPLE_FILE, export_batch, read_labels
from patchpulse.labeling.limits import USAGE_FILE, QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError
from patchpulse.labeling.silver import IDS_FILE, SILVER_DIR
from patchpulse.labeling.teacher import ReviewIn, review_inputs
from patchpulse.labeling.teachers import ModelConfig, load_model_config
from patchpulse.labeling.topics_pilot import (
    DECISION_1,
    DECISION_2,
    compare_topics,
    decision_2_test,
    draw_pilot,
    pilot_batches,
    read_batch_labels,
    render_decision_2,
    render_pilot,
)
from patchpulse.labeling.topics_v2 import DecisionPrompt, labels_at, prompt_d1, prompt_d2
from patchpulse.models.snapshot import load_snapshot

log = logging.getLogger("patchpulse.models.topics")

PILOT_DIR = "pilot_v2"  # in data/local: its batches hold review text
PILOT_SEED = 20261222
PILOT_REPORT = Path("reports") / "aspects" / "topics-v2-pilot.md"
DECISION_REPORT = Path("reports") / "aspects" / "decision-2.md"
MAX_UNANSWERED = 0.01  # content Google blocks; more than this and a report would mislead


def register(commands: Any) -> None:
    topics = commands.add_parser("topics", help="topics v2: pilot and Decision 2 test")
    sub = topics.add_subparsers(dest="topics_command", required=True)
    draw = sub.add_parser("draw", help="draw the pilot and write its batches")
    draw.add_argument("--force", action="store_true", help="start the pilot over")
    ask = sub.add_parser("ask", help="ask the Decision models (sends reviews to Google)")
    only = ask.add_mutually_exclusive_group()
    only.add_argument("--check", action="store_true", help="send nothing; print what's left")
    only.add_argument("--smoke", action="store_true", help="one invented review with each key")
    sub.add_parser("report", help="write the pilot and Decision 2 reports")


def run(args: argparse.Namespace, settings: LabSettings) -> int:
    if args.topics_command == "draw":
        return _draw(settings, force=args.force)
    if args.topics_command == "report":
        return _report(settings)
    return _smoke(settings) if args.smoke else _ask(settings, check=args.check)


def _refuse(message: str) -> int:
    print(f"patchpulse-ml: {message}", file=sys.stderr)
    return 2


def _pilot(settings: LabSettings) -> Path:
    return settings.data_dir / PILOT_DIR


def _draw(settings: LabSettings, *, force: bool) -> int:
    folder = _pilot(settings)
    if (folder / "sample.csv").exists() and not force:
        return _refuse("the pilot is already drawn; --force would orphan its labels")
    snapshot = load_snapshot(settings.data_dir)
    exclude = {int(i) for i in pd.read_csv(settings.gold_dir / SAMPLE_FILE)["review_id"]}
    silver = settings.data_dir / SILVER_DIR / IDS_FILE
    if silver.exists():
        exclude |= {int(i) for i in pd.read_parquet(silver)["review_id"]}
    sample = draw_pilot(snapshot, exclude_ids=exclude, seed=PILOT_SEED)
    folder.mkdir(parents=True, exist_ok=True)
    batches = pilot_batches(sample)
    for number, ids in enumerate(batches, start=1):
        export_batch(sample, snapshot, ids, folder / f"batch-{number}.jsonl")
    sample.to_csv(folder / "sample.csv", index=False, lineterminator="\n")
    groups = ", ".join(f"{name} {n}" for name, n in sample["group"].value_counts().items())
    print(f"pilot: {len(sample)} reviews in {len(batches)} batches ({groups}); {folder}")
    return 0


def _keys(settings: LabSettings) -> list[tuple[str, str]]:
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


def _clients(settings: LabSettings, model: ModelConfig) -> list[DecisionClient]:
    return [
        DecisionClient(
            key,
            httpx2.Client(),
            RequestLimiter(model, state_path=settings.data_dir / file),
            model,
        )
        for file, key in _keys(settings)
    ]


@dataclass(frozen=True)
class _Job:
    model: str
    prompt: DecisionPrompt
    what: str
    ids: tuple[int, ...]


def _gold_split(settings: LabSettings) -> dict[str, list[int]]:
    sample = pd.read_csv(settings.gold_dir / SAMPLE_FILE)
    return {
        split: sorted(int(i) for i in sample.loc[sample["split"] == split, "review_id"])
        for split in ("dev", "test")
    }


def _jobs(settings: LabSettings) -> list[_Job]:
    gold = _gold_split(settings)
    pilot = pd.read_csv(_pilot(settings) / "sample.csv")["review_id"]
    return [
        _Job(DECISION_2, prompt_d1(), "gold dev and test", (*gold["dev"], *gold["test"])),
        _Job(DECISION_1, prompt_d1(), "gold test", tuple(gold["test"])),
        _Job(DECISION_2, prompt_d2(), "pilot", tuple(int(i) for i in pilot)),
    ]


def _store(settings: LabSettings) -> ScoreStore:
    return ScoreStore(settings.data_dir / SCORES_FILE)


def _ask(settings: LabSettings, *, check: bool) -> int:
    if not (_pilot(settings) / "sample.csv").exists():
        return _refuse("draw the pilot first: patchpulse-ml topics draw")
    jobs, store = _jobs(settings), _store(settings)
    if check:
        print(f"{len(_keys(settings))} keys")
        for job in jobs:
            done = len(store.get_many(job.ids, model=job.model, digest=job.prompt.digest))
            print(
                f"{job.model}, prompt {job.prompt.name}, {job.what}: "
                f"{done} of {len(job.ids)} answered"
            )
        return 0
    config = load_model_config()
    clients = {
        name: _clients(settings, config.candidates[name]) for name in (DECISION_1, DECISION_2)
    }
    snapshot = load_snapshot(settings.data_dir)
    unfinished = False
    for job in jobs:
        reviews: list[ReviewIn] = review_inputs(snapshot, job.ids)
        result = score_reviews(clients[job.model], store, reviews, job.prompt, model=job.model)
        blocked = sum(n for code, n in result.refused.items() if code in CONTENT_BLOCKS)
        unfinished |= result.remaining > blocked
        notes = [f"{code} {n}" for code, n in sorted(result.refused.items())]
        notes += [f"{key} stopped: {why}" for key, why in sorted(result.stopped.items())]
        print(
            f"{job.model}, prompt {job.prompt.name}, {job.what}: {result.scored} answered now, "
            f"{result.cached} before, {result.remaining} left"
            + (f" ({'; '.join(notes)})" if notes else "")
        )
    if unfinished:
        print("patchpulse-ml: not finished: run the same command again later", file=sys.stderr)
        return 1
    return 0


def _smoke(settings: LabSettings) -> int:
    model = load_model_config().candidates[DECISION_2]
    prompt = prompt_d2()
    review = ReviewIn(0, "An Invented Game", False, SMOKE_REVIEW)
    failed = False
    for number, client in enumerate(_clients(settings, model), start=1):
        try:
            answer = client.decide(prompt.input_for(review), prompt.questions)
        except (TeacherRequestError, TeacherUnavailableError, QuotaExhaustedError) as error:
            print(f"key {number}: failed: {error}")
            failed = True
            continue
        yes = ", ".join(f"{code} {p:.2f}" for code, p in answer.noul.items() if p >= 0.5)
        print(f"key {number}: {answer.input_tokens} tokens; yes: {yes or 'none'}")
    return 1 if failed else 0


def _report(settings: LabSettings) -> int:
    folder = _pilot(settings)
    if not (folder / "sample.csv").exists():
        return _refuse("draw the pilot first: patchpulse-ml topics draw")
    jobs, store = _jobs(settings), _store(settings)
    answers: list[Mapping[int, Mapping[str, float]]] = []
    for job in jobs:
        found = store.get_many(job.ids, model=job.model, digest=job.prompt.digest)
        if len(job.ids) - len(found) > MAX_UNANSWERED * len(job.ids):
            return _refuse(
                f"{job.what}: {len(found)} of {len(job.ids)} answered by {job.model}; run "
                "patchpulse-ml topics ask first"
            )
        answers.append(found)
    new_gold, old_test, pilot = answers
    claude: dict[int, frozenset[str]] = {}
    batches: Sequence[Sequence[int]] = pilot_batches(pd.read_csv(folder / "sample.csv"))
    for number, ids in enumerate(batches, start=1):
        path = folder / f"labels-{number}.csv"
        if not path.exists():
            return _refuse(f"{path} is missing: Claude's labels for batch {number}")
        try:
            claude |= read_batch_labels(path, ids)
        except ValueError as error:
            return _refuse(str(error))
    truth = read_labels(settings.gold_dir / CLAUDE_LABELS_FILE)
    split = _gold_split(settings)
    result = decision_2_test(
        {i: truth[i] for i in split["dev"]},
        {i: truth[i] for i in split["test"]},
        new_dev=new_gold,
        new_test={i: new_gold[i] for i in split["test"] if i in new_gold},
        old_test=old_test,
    )
    rows = compare_topics(claude, {i: labels_at(p, result.cutoff) for i, p in pilot.items()})
    PILOT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    pilot_text = render_pilot(rows, n=len(claude), cutoff=result.cutoff)
    PILOT_REPORT.write_text(pilot_text, encoding="utf-8", newline="\n")
    DECISION_REPORT.write_text(render_decision_2(result), encoding="utf-8", newline="\n")
    print(f"{pilot_text}\n{render_decision_2(result)}")
    return 0
