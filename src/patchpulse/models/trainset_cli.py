"""`patchpulse-ml trainset`: topics v2's training set, on Seif's machine (rules: labeling/
silver_v2.py).

    trainset draw     Draw the 30,000 reviews (data/local/trainset_v2/: ids, no text). Needs the
                      test set drawn first, and every tracked game's whole history.
    trainset ask      Ask Decision 2 about them (prompt d4). Seif runs it: it sends reviews to
                      Google's free tier. That's more than a day's quota: `--keep-going` waits for
                      the reset and goes on, with the computer awake. A rerun asks only for what's
                      missing; `--check` sends nothing and prints what's left.
    trainset export   Write the labels, without text, to data/silver/v2/labels.csv for git.

October's labels stay in data/silver/labels.csv: the monthly retrain reads them until the site
moves to the 15 topics. Everything printed is counts.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from patchpulse.config import LabSettings
from patchpulse.ingest.games import GAMES_FILE, load_games
from patchpulse.labeling.silver_v2 import draw_training_set
from patchpulse.labeling.taxonomy import format_aspects
from patchpulse.labeling.topics_pilot import DECISION_2
from patchpulse.labeling.topics_v2 import TOPICS, prompt_d4, teacher_labels
from patchpulse.models.snapshot import load_snapshot, require_whole_history
from patchpulse.models.testset_cli import drawn_reviews
from patchpulse.models.topics_cli import Job, ask_jobs, stored_answers, used_reviews

LOCAL_DIR = "trainset_v2"  # in data/local
IDS_FILE = "ids.csv"
LABELS = Path("data") / "silver" / "v2" / "labels.csv"
DRAW_SEED = 20261227


def register(commands: Any) -> None:
    trainset = commands.add_parser("trainset", help="topics v2: the training set")
    sub = trainset.add_subparsers(dest="trainset_command", required=True)
    sub.add_parser("draw", help="draw the reviews")
    ask = sub.add_parser("ask", help="ask Decision 2 (sends reviews to Google)")
    only = ask.add_mutually_exclusive_group()
    only.add_argument("--check", action="store_true", help="send nothing; print what's left")
    only.add_argument("--keep-going", action="store_true", help="wait for each day's quota")
    sub.add_parser("export", help="write the labels for git")


def run(args: argparse.Namespace, settings: LabSettings) -> int:
    try:
        if args.trainset_command == "draw":
            return _draw(settings)
        if args.trainset_command == "export":
            return _export(settings)
        return ask_jobs(settings, [_job(settings)], check=args.check, keep_going=args.keep_going)
    except (ValueError, FileNotFoundError) as error:
        print(f"patchpulse-ml: {error}", file=sys.stderr)
        return 2


def _ids_file(settings: LabSettings) -> Path:
    return settings.data_dir / LOCAL_DIR / IDS_FILE


def _drawn(settings: LabSettings) -> pd.DataFrame:
    path = _ids_file(settings)
    if not path.exists():
        raise FileNotFoundError("run patchpulse-ml trainset draw first")
    return pd.read_csv(path)


def _job(settings: LabSettings) -> Job:
    ids = tuple(int(i) for i in _drawn(settings)["review_id"])
    return Job(DECISION_2, prompt_d4(), "training reviews", ids)


def _draw(settings: LabSettings) -> int:
    path = _ids_file(settings)
    if path.exists():
        raise ValueError("the training set is already drawn: a new draw would orphan its answers")
    exclude = drawn_reviews(settings) | used_reviews(settings)
    snapshot = load_snapshot(settings.data_dir)
    require_whole_history(snapshot, load_games(GAMES_FILE))
    sample = draw_training_set(snapshot, exclude_ids=exclude, seed=DRAW_SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, lineterminator="\n")
    sources = ", ".join(f"{n} {name}" for name, n in sample["source"].value_counts().items())
    print(
        f"{len(sample)} reviews ({sources}); {(sample['split'] == 'holdout').sum()} held out, "
        f"{sample['language'].nunique()} languages"
    )
    return 0


def _export(settings: LabSettings) -> int:
    drawn, job = _drawn(settings), _job(settings)
    scores = stored_answers(settings, [job], "trainset ask")[0]
    # A review Google blocked has no answer: it's left out, never guessed.
    kept = drawn[drawn["review_id"].isin(set(scores))].sort_values("review_id")
    topics = [teacher_labels(scores[int(i)]) for i in kept["review_id"]]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "review_id": kept["review_id"],
            "aspects": [format_aspects(found, TOPICS) for found in topics],
            "split": kept["split"],
            "source": kept["source"],
            "model": job.model,
            "prompt_hash": job.prompt.digest,
        }
    ).to_csv(LABELS, index=False, lineterminator="\n")
    counts = Counter(code for found in topics for code in found)
    print(
        f"{len(kept)} of {len(drawn)} reviews to {LABELS.as_posix()}: "
        + ", ".join(f"{code} {counts[code]}" for code in TOPICS)
    )
    return 0
