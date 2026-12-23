"""`patchpulse-ml topics`: topics v2's pilot and the Decision 2 test, on Seif's machine.

    topics draw     Draw the pilot's 500 reviews and write them in batches for the annotators.
    topics ask      Ask Decision 2 about the gold reviews (prompt d1) and the pilot (prompt d2), and
                    Decision 1 about gold test. Seif runs it: it sends reviews to Google's free
                    tier. A rerun asks only for what's missing. `--check` sends nothing and prints
                    what's left; `--smoke` sends one invented review with each key.
    topics report   Write both reports (reports/aspects/) once every answer and label is in.

`--second` on each does the same for the pilot's second round: 300 new reviews for the topic that
failed and the two new ones, and prompt d3 for them and for the pilot's 500. `--third` is the last
try for `enjoyment` and `community`: prompt d4, for 200 new reviews and the second round's 300.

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
from patchpulse.labeling.decision_scores import (
    SCORES_FILE,
    ScoreStore,
    score_reviews,
    score_until_done,
)
from patchpulse.labeling.decisions import CONTENT_BLOCKS, DecisionClient
from patchpulse.labeling.gold import CLAUDE_LABELS_FILE, SAMPLE_FILE, export_batch, read_labels
from patchpulse.labeling.limits import USAGE_FILE, QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError
from patchpulse.labeling.silver import IDS_FILE, SILVER_DIR
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import ReviewIn, review_inputs
from patchpulse.labeling.teachers import ModelConfig, load_model_config
from patchpulse.labeling.topics_pilot import (
    DECISION_1,
    DECISION_2,
    RETRIED,
    THIRD_CUTOFF,
    compare_topics,
    decision_2_test,
    draw_pilot,
    draw_second,
    draw_third,
    no_topic_row,
    pilot_batches,
    read_batch_labels,
    render_decision_2,
    render_pilot,
    render_second,
    render_third,
    tune_one_cutoff,
    tune_topics_cutoff,
    with_new_labels,
)
from patchpulse.labeling.topics_v2 import (
    PILOT_ASKED,
    TOPICS,
    DecisionPrompt,
    labels_at,
    prompt_d1,
    prompt_d2,
    prompt_d3,
    prompt_d4,
)
from patchpulse.models.snapshot import Snapshot, load_snapshot

log = logging.getLogger("patchpulse.models.topics")

PILOT_DIR = "pilot_v2"  # in data/local: its batches hold review text
PILOT_SEED = 20261222
SECOND_DIR = "pilot_v2_second"
SECOND_SEED = 20261223
THIRD_DIR = "pilot_v2_third"
THIRD_SEED = 20261224
FOLDERS = {1: PILOT_DIR, 2: SECOND_DIR, 3: THIRD_DIR}
FLAGS = {1: "", 2: " --second", 3: " --third"}  # what a round adds to each command
PILOT_REPORT = Path("reports") / "aspects" / "topics-v2-pilot.md"
SECOND_REPORT = Path("reports") / "aspects" / "topics-v2-second-round.md"
THIRD_REPORT = Path("reports") / "aspects" / "topics-v2-third-round.md"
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
    report = sub.add_parser("report", help="write the pilot and Decision 2 reports")
    for command in (draw, ask, report):
        rounds = command.add_mutually_exclusive_group()
        for number, name in ((2, "second"), (3, "third")):
            rounds.add_argument(
                f"--{name}",
                dest="round",
                action="store_const",
                const=number,
                help=f"the pilot's {name} round",
            )
        command.set_defaults(round=1)


def run(args: argparse.Namespace, settings: LabSettings) -> int:
    if args.topics_command == "draw":
        return _draw(settings, args.round, force=args.force)
    if args.topics_command == "report":
        return {1: _report, 2: _report_second, 3: _report_third}[args.round](settings)
    return _smoke(settings) if args.smoke else _ask(settings, args.round, check=args.check)


def _refuse(message: str) -> int:
    print(f"patchpulse-ml: {message}", file=sys.stderr)
    return 2


def _folder(settings: LabSettings, number: int) -> Path:
    return settings.data_dir / FOLDERS[number]


def _drawn(settings: LabSettings, number: int) -> tuple[int, ...]:
    """The round's reviews, in the order they were written."""
    sample = pd.read_csv(_folder(settings, number) / "sample.csv")
    return tuple(int(i) for i in sample["review_id"])


def _undrawn(settings: LabSettings, last: int) -> int | None:
    """The first of the rounds up to `last` that isn't drawn yet."""
    rounds = range(1, last + 1)
    return next((n for n in rounds if not (_folder(settings, n) / "sample.csv").exists()), None)


def _draw_first(number: int) -> int:
    return _refuse(f"draw the reviews first: patchpulse-ml topics draw{FLAGS[number]}")


def used_reviews(settings: LabSettings, *, before: int = len(FOLDERS) + 1) -> set[int]:
    """The reviews already used: gold, the first training set, and the rounds before `before`."""
    used = {int(i) for i in pd.read_csv(settings.gold_dir / SAMPLE_FILE)["review_id"]}
    silver = settings.data_dir / SILVER_DIR / IDS_FILE
    if silver.exists():
        used |= {int(i) for i in pd.read_parquet(silver)["review_id"]}
    for number in range(1, before):
        if (_folder(settings, number) / "sample.csv").exists():
            used |= set(_drawn(settings, number))
    return used


def write_batches(folder: Path, sample: pd.DataFrame, snapshot: Snapshot) -> int:
    """A labelling folder: `sample.csv` and one file per 100 reviews. Returns the batches."""
    folder.mkdir(parents=True, exist_ok=True)
    batches = pilot_batches(sample)
    for number, ids in enumerate(batches, start=1):
        export_batch(sample, snapshot, ids, folder / f"batch-{number}.jsonl")
    sample.to_csv(folder / "sample.csv", index=False, lineterminator="\n")
    return len(batches)


def _draw(settings: LabSettings, number: int, *, force: bool) -> int:
    folder = _folder(settings, number)
    if (earlier := _undrawn(settings, number - 1)) is not None:
        return _draw_first(earlier)
    if (folder / "sample.csv").exists() and not force:
        return _refuse(f"{folder.name} is already drawn; --force would orphan its labels")
    snapshot = load_snapshot(settings.data_dir)
    exclude = used_reviews(settings, before=number)
    draw, seed = {
        1: (draw_pilot, PILOT_SEED),
        2: (draw_second, SECOND_SEED),
        3: (draw_third, THIRD_SEED),
    }[number]
    sample = draw(snapshot, exclude_ids=exclude, seed=seed)
    batches = write_batches(folder, sample, snapshot)
    groups = ", ".join(f"{name} {n}" for name, n in sample["group"].value_counts().items())
    print(f"{folder.name}: {len(sample)} reviews in {batches} batches ({groups}); {folder}")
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
class Job:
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


def _jobs(settings: LabSettings) -> list[Job]:
    gold = _gold_split(settings)
    return [
        Job(DECISION_2, prompt_d1(), "gold dev and test", (*gold["dev"], *gold["test"])),
        Job(DECISION_1, prompt_d1(), "gold test", tuple(gold["test"])),
        Job(DECISION_2, prompt_d2(), "pilot", _drawn(settings, 1)),
    ]


def _second_jobs(settings: LabSettings) -> list[Job]:
    return [
        Job(DECISION_2, prompt_d3(), "pilot", _drawn(settings, 1)),
        Job(DECISION_2, prompt_d3(), "new reviews", _drawn(settings, 2)),
    ]


def _third_jobs(settings: LabSettings) -> list[Job]:
    return [
        Job(DECISION_2, prompt_d4(), "second round", _drawn(settings, 2)),
        Job(DECISION_2, prompt_d4(), "new reviews", _drawn(settings, 3)),
    ]


def _store(settings: LabSettings) -> ScoreStore:
    return ScoreStore(settings.data_dir / SCORES_FILE)


def _ask(settings: LabSettings, number: int, *, check: bool) -> int:
    if (earlier := _undrawn(settings, number)) is not None:
        return _draw_first(earlier)
    return ask_jobs(
        settings, {1: _jobs, 2: _second_jobs, 3: _third_jobs}[number](settings), check=check
    )


def ask_jobs(
    settings: LabSettings, jobs: Sequence[Job], *, check: bool, keep_going: bool = False
) -> int:
    """Ask what isn't answered yet, or only say what's left (`check`). `keep_going` waits for the
    daily quota's reset and for Google's outages, then goes on."""
    store = _store(settings)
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
    names = sorted({job.model for job in jobs})
    clients = {name: _clients(settings, config.candidates[name]) for name in names}
    snapshot = load_snapshot(settings.data_dir)
    unfinished = False
    score = score_until_done if keep_going else score_reviews
    for job in jobs:
        reviews: list[ReviewIn] = review_inputs(snapshot, job.ids)
        result = score(clients[job.model], store, reviews, job.prompt, model=job.model)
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
    prompt = prompt_d4()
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


def stored_answers(
    settings: LabSettings, jobs: Sequence[Job], command: str
) -> list[Mapping[int, Mapping[str, float]]]:
    """Each job's stored probabilities; ValueError when too many are missing."""
    store = _store(settings)
    answers: list[Mapping[int, Mapping[str, float]]] = []
    for job in jobs:
        found = store.get_many(job.ids, model=job.model, digest=job.prompt.digest)
        if len(job.ids) - len(found) > MAX_UNANSWERED * len(job.ids):
            raise ValueError(
                f"{job.what}: {len(found)} of {len(job.ids)} answered by {job.model}; run "
                f"patchpulse-ml {command} first"
            )
        answers.append(found)
    return answers


def batch_labels(
    folder: Path, known: Sequence[str], *, name: str = "labels"
) -> dict[int, frozenset[str]]:
    claude: dict[int, frozenset[str]] = {}
    batches: Sequence[Sequence[int]] = pilot_batches(pd.read_csv(folder / "sample.csv"))
    for number, ids in enumerate(batches, start=1):
        path = folder / f"{name}-{number}.csv"
        if not path.exists():
            raise ValueError(f"{path} is missing: Claude's labels for batch {number}")
        claude |= read_batch_labels(path, ids, known=known)
    return claude


def _report_second(settings: LabSettings) -> int:
    if (earlier := _undrawn(settings, 2)) is not None:
        return _draw_first(earlier)
    try:
        old, new = stored_answers(settings, _second_jobs(settings), "topics ask --second")
        claude_old = batch_labels(_folder(settings, 1), PILOT_ASKED)
        claude_new = batch_labels(_folder(settings, 2), TOPICS)
    except ValueError as error:
        return _refuse(str(error))
    cutoff = tune_topics_cutoff(claude_old, old)
    model_old = {i: labels_at(p, cutoff) for i, p in old.items()}
    model_new = {i: labels_at(p, cutoff) for i, p in new.items()}
    text = render_second(
        compare_topics(claude_old, model_old, TOPICS),
        compare_topics(claude_new, model_new, TOPICS),
        no_topic_row(claude_new, model_new),
        pilot_reviews=len(claude_old),
        new_reviews=len(claude_new),
        cutoff=cutoff,
    )
    SECOND_REPORT.parent.mkdir(parents=True, exist_ok=True)
    SECOND_REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def _report_third(settings: LabSettings) -> int:
    if (earlier := _undrawn(settings, 3)) is not None:
        return _draw_first(earlier)
    second = _folder(settings, 2)
    try:
        _, tuned_d3 = stored_answers(settings, _second_jobs(settings), "topics ask --second")
        tuned_d4, new = stored_answers(settings, _third_jobs(settings), "topics ask --third")
        tuned_claude = with_new_labels(
            batch_labels(second, TOPICS), batch_labels(second, RETRIED, name="two-topics")
        )
        claude = batch_labels(_folder(settings, 3), TOPICS)
        cutoffs = {code: tune_one_cutoff(code, tuned_claude, tuned_d4) for code in RETRIED}
    except ValueError as error:
        return _refuse(str(error))

    def labels(
        scores: Mapping[int, Mapping[str, float]], own: Mapping[str, float]
    ) -> dict[int, frozenset[str]]:
        return {i: labels_at(p, THIRD_CUTOFF, own=own) for i, p in scores.items()}

    text = render_third(
        tuning=(tuned_claude, labels(tuned_d3, {}), labels(tuned_d4, cutoffs)),
        new=(claude, labels(new, cutoffs)),
        cutoffs=cutoffs,
    )
    THIRD_REPORT.parent.mkdir(parents=True, exist_ok=True)
    THIRD_REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def _report(settings: LabSettings) -> int:
    folder = _folder(settings, 1)
    if _undrawn(settings, 1) is not None:
        return _draw_first(1)
    try:
        new_gold, old_test, pilot = stored_answers(settings, _jobs(settings), "topics ask")
        claude = batch_labels(folder, PILOT_ASKED)
    except ValueError as error:
        return _refuse(str(error))
    truth = read_labels(settings.gold_dir / CLAUDE_LABELS_FILE, V1_ASPECTS)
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
