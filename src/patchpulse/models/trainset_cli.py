"""`patchpulse-ml trainset`: topics v2's training set, on Seif's machine (rules: labeling/
silver_v2.py).

    trainset draw     Draw the 30,000 reviews (data/local/trainset_v2/: ids, no text). Needs the
                      test set drawn first, and every tracked game's whole history.
    trainset ask      Ask Decision 2 about them (prompt d4). Seif runs it: it sends reviews to
                      Google's free tier. That's more than a day's quota: `--keep-going` waits for
                      the reset and goes on, with the computer awake. A rerun asks only for what's
                      missing; `--check` sends nothing and prints what's left.
    trainset export   Write the labels, without text, to data/silver/v2/labels.csv for git.
    trainset train    Train S0 on them, into build/models/ (a local folder, not for git).
    trainset report   Score the newest of those models on the finished test set, write
                      reports/aspects/topics-v2-model.md and record the scores in its model.json.
    trainset register Upload that model to DagsHub as the champion and pin it in
                      models/champion.yaml. The site changes when the pin is merged and deployed.

The monthly retrain in Azure trains on the same labels (models/retrain.py). Everything printed is
counts and scores.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from patchpulse.config import LabSettings
from patchpulse.ingest.games import GAMES_FILE, load_games
from patchpulse.labeling.gold_v2 import no_topic_share, score_topics
from patchpulse.labeling.silver_v2 import RANDOM, draw_training_set
from patchpulse.labeling.taxonomy import ASPECT_NAMES, format_aspects, parse_aspects
from patchpulse.labeling.topics_pilot import DECISION_2
from patchpulse.labeling.topics_v2 import TOPICS, prompt_d4, teacher_labels
from patchpulse.models.artifact import (
    ArtifactError,
    Scorer,
    load_scorer,
    new_version,
    read_artifact,
    record_metrics,
)
from patchpulse.models.champion import pin_for, register_models, write_pin
from patchpulse.models.metrics import prf
from patchpulse.models.s0 import S0Params
from patchpulse.models.snapshot import load_snapshot, require_whole_history
from patchpulse.models.split import Split
from patchpulse.models.testset_cli import drawn_reviews, read_test_set
from patchpulse.models.topics_cli import Job, ask_jobs, stored_answers, used_reviews
from patchpulse.models.topics_train import train_aspect_model
from patchpulse.models.tracking import require_tracking
from patchpulse.models.training import MODELS_DIR
from patchpulse.models.weighted_scores import recorded_scores

LOCAL_DIR = "trainset_v2"  # in data/local
IDS_FILE = "ids.csv"
LABELS = Path("data") / "silver" / "v2" / "labels.csv"
REPORT = Path("reports") / "aspects" / "topics-v2-model.md"
DRAW_SEED = 20261227
PARAMS = S0Params()
JOBS = 2  # models trained at once: more could fill a 16 GB laptop


def register(commands: Any) -> None:
    trainset = commands.add_parser("trainset", help="topics v2: the training set")
    sub = trainset.add_subparsers(dest="trainset_command", required=True)
    sub.add_parser("draw", help="draw the reviews")
    ask = sub.add_parser("ask", help="ask Decision 2 (sends reviews to Google)")
    only = ask.add_mutually_exclusive_group()
    only.add_argument("--check", action="store_true", help="send nothing; print what's left")
    only.add_argument("--keep-going", action="store_true", help="wait for each day's quota")
    sub.add_parser("export", help="write the labels for git")
    sub.add_parser("train", help="train S0 on the labels")
    sub.add_parser("report", help="score the newest model on the test set")
    sub.add_parser("register", help="make the newest model the champion (DagsHub and the pin)")


def run(args: argparse.Namespace, settings: LabSettings) -> int:
    try:
        if args.trainset_command == "ask":
            job = _job(settings)
            return ask_jobs(settings, [job], check=args.check, keep_going=args.keep_going)
        commands = {
            "draw": _draw,
            "export": _export,
            "train": _train,
            "report": _report,
            "register": _register,
        }
        return commands[args.trainset_command](settings)
    except (ArtifactError, ValueError, FileNotFoundError) as error:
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


def labelled_reviews(settings: LabSettings, texts: pd.Series) -> tuple[pd.DataFrame, Split]:
    """The committed labels with their reviews' texts, in the file's order."""
    if not LABELS.exists():
        raise FileNotFoundError("run patchpulse-ml trainset export first")
    rows = pd.read_csv(LABELS, keep_default_na=False)
    ids = [int(i) for i in rows["review_id"]]
    if drawn_reviews(settings) & set(ids):
        raise ValueError("the training labels hold reviews of the test set")
    found = [parse_aspects(cell, TOPICS) for cell in rows["aspects"]]
    labels = np.array([[code in topics for code in TOPICS] for topics in found], dtype=bool)
    return rows, Split(ids=ids, texts=[str(texts[i]) for i in ids], labels=labels)


def only(data: Split, rows: pd.Series) -> Split:
    at = np.flatnonzero(rows)
    return Split([data.ids[i] for i in at], [data.texts[i] for i in at], data.labels[at])


def _texts(settings: LabSettings) -> pd.Series:
    return load_snapshot(settings.data_dir).reviews.set_index("review_id")["text"]


def _train(settings: LabSettings) -> int:
    rows, everything = labelled_reviews(settings, _texts(settings))
    training = rows["split"] == "train"
    random = (rows.loc[training, "source"] == RANDOM).to_numpy()
    version = new_version()
    model_dir = MODELS_DIR / f"s0-{version}"
    result = train_aspect_model(
        only(everything, training),
        scored=random,
        model_dir=model_dir,
        version=version,
        params=PARAMS,
        jobs=JOBS,
    )
    print(
        f"{model_dir.as_posix()}: trained on {training.sum()} reviews; cuts tuned on the "
        f"{result.tuned_on} random ones, "
        f"each scored by a model that hadn't seen it\nF1 against Decision 2 there: "
        + ", ".join(f"{code} {f1:.2f}" for code, f1 in zip(TOPICS, result.f1, strict=True))
        + f"; mean {result.f1.mean():.3f}"
    )
    return 0


def _newest_model() -> Path:
    """The last model trained here (versions sort by time)."""
    folders = sorted(MODELS_DIR.glob("s0-*"))
    if not folders:
        raise FileNotFoundError("run patchpulse-ml trainset train first")
    return folders[-1]


def _labels(model: Scorer, texts: list[str]) -> NDArray[np.bool_]:
    return model.labels(model.predict_proba(texts))


def _topics_of(model: Scorer, ids: list[int], texts: list[str]) -> dict[int, frozenset[str]]:
    given = _labels(model, texts)
    return {
        i: frozenset(code for code, on in zip(TOPICS, row, strict=True) if on)
        for i, row in zip(ids, given, strict=True)
    }


def _report(settings: LabSettings) -> int:
    sample, claude, teacher = read_test_set(settings)
    model_dir = _newest_model()
    model, texts = load_scorer(model_dir), _texts(settings)
    ids = [int(i) for i in sample["review_id"]]
    given = _topics_of(model, ids, [str(texts[i]) for i in ids])
    rows, everything = labelled_reviews(settings, texts)
    held = only(everything, rows["split"] == "holdout")
    fidelity = prf(held.labels, _labels(model, held.texts)).f1
    ours, theirs = score_topics(sample, claude, given), score_topics(sample, claude, teacher)
    lines = [
        "# Topics v2: the model",
        "",
        f"S0 (TF-IDF and logistic regression), version {model.artifact.version}, trained on "
        f"{(rows['split'] == 'train').sum()} reviews labelled by Gemini Decision 2. The test "
        f"set is Claude's labels ({len(ids)} reviews, [report](topics-v2-test-set.md)), weighted "
        "back to ordinary reviews; no person has checked them. No test review was trained on, "
        "and the cuts were tuned on training reviews.",
        "",
        "| Topic | Test reviews | Share of ordinary reviews | Model F1 | 95% interval | "
        "Decision 2 F1 | Model F1 against Decision 2 |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {ASPECT_NAMES[code]} | {ours.support[n]} | {ours.share[n]:.1%} | "
            f"{ours.f1[n]:.2f} | {ours.low[n]:.2f} to {ours.high[n]:.2f} | "
            f"{theirs.f1[n]:.2f} | {fidelity[n]:.2f} |"
            for n, code in enumerate(TOPICS)
        ),
        "",
        f"Mean F1 over the {len(TOPICS)} topics: model {ours.macro_f1:.2f} "
        f"({ours.macro_low:.2f} to {ours.macro_high:.2f}), Decision 2 {theirs.macro_f1:.2f}. "
        f"The last column is on {len(held.ids)} training reviews held out, with "
        f"Decision 2's labels as the truth (mean {fidelity.mean():.2f}).",
        "",
        f"Ordinary reviews that give no reason: {no_topic_share(sample, claude):.0%} by Claude's "
        f"labels, {no_topic_share(sample, given):.0%} by the model's.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    record_metrics(model_dir, recorded_scores(ours))
    print("\n".join(lines))
    return 0


def _register(settings: LabSettings) -> int:
    model_dir = _newest_model()
    if "test_macro_f1" not in read_artifact(model_dir).metrics:
        raise ValueError("run patchpulse-ml trainset report first: the site shows its scores")
    require_tracking()
    registered = register_models({"s0": model_dir}, champion="s0", challenger=None)["s0"]
    write_pin(pin_for(registered, model_dir))
    print(
        f"{model_dir.name} is aspect-classifier version {registered.version}, "
        "pinned in models/champion.yaml"
    )
    return 0
