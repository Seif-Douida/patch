import type { Metadata } from "next";
import Link from "next/link";

import { StatusChip } from "@/components/CheckSummary";
import { DataChip } from "@/components/DataAnswer";
import { LevelBar } from "@/components/LevelBar";
import { EVAL_REPORT_URL, REPO_URL } from "@/components/MethodNote";
import {
  dataInputs,
  modelAnswer,
  openRuleIds,
  QUESTIONS,
  reportsAnswer,
  reviewsAnswer,
  type Status,
} from "@/lib/answers";
import { aspectLabel } from "@/lib/aspects";
import { loadAlerts, loadIndex, loadMonitoring } from "@/lib/data";
import {
  ANSWERS,
  BEST_SEEN,
  DATES_CHECKED,
  dropsTitle,
  HIDDEN_DROPS,
  ONE_ORDINARY_DAY_IN,
  UPDATES_CHECKED,
  WORST_SEEN,
} from "@/lib/howWeKnow";
import { capital, numberWord } from "@/lib/levelWords";

export const metadata: Metadata = {
  title: "How we know",
  description:
    "How PatchPulse tests its reports: drops of a known size, hidden in real reviews, and what the reports say about them.",
};

const FILES = `${REPO_URL}/blob/main`;

/**
 * "Can I trust this?" (site design, 24 Dec): one picture of what the reports see and miss, what
 * each answer means, why no cause is named, and tonight's checks. The nightly checks themselves
 * stay on the Monitoring page, one click away.
 */
export default function HowWeKnowPage() {
  const index = loadIndex();
  const alerts = loadAlerts();
  const scores = Object.entries(index.aspect_model?.aspect_f1 ?? {}).sort(([, a], [, b]) => b - a);

  return (
    <div className="answer-page">
      <header className="answer">
        <h1>
          <span className="answer-subject">How we know</span>{" "}
          <span>We test our reports where we know the answer</span>
        </h1>
        <p className="answer-line">
          We hide drops of a known size in reviews from quiet days, then check what a report says.
        </p>
      </header>

      <section aria-labelledby="drops-title">
        <h2 id="drops-title">{dropsTitle()}</h2>
        <p className="bar-key" id="drops-key">
          How often a report calls a clear change, by the size of the hidden drop.
        </p>
        <ul className="drops" aria-label="How often a report calls a clear change">
          {HIDDEN_DROPS.map(({ name, hidden, share }) => (
            <li key={name}>
              <span className="drop-name">{name}</span>{" "}
              <LevelBar now={share} usual={null} tone={hidden ? "positive" : "negative"} />
              <strong>{share}%</strong>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="answers-title">
        <h2 id="answers-title">What each answer means</h2>
        <p className="bar-key">And how many of the {UPDATES_CHECKED} updates we checked got it.</p>
        <ul className="answer-meanings">
          {ANSWERS.map(({ level, name, meaning, updates }) => (
            <li key={level}>
              <span className="update-level" data-level={level}>
                {name}
              </span>
              <span className="answer-meaning">{meaning}</span>
              <span className="answer-count">{updates} updates</span>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="cause-title">
        <h2 id="cause-title">Why we name no cause</h2>
        <p className="answer-text">
          We had a rule naming the update behind a change. On 30 games it had never seen, it{" "}
          <a href={`${FILES}/reports/evals/new-games.md`}>failed 4 of its 5 tests</a>, so we took it
          out. A report lists what came out around the change.
        </p>
      </section>

      <section aria-labelledby="steps-title">
        <h2 id="steps-title">From a review to an answer</h2>
        <ol className="steps">
          <li>
            <h3>Collect</h3>
            <p>Steam reviews of {index.games.length} games, every other night.</p>
          </li>
          <li>
            <h3>Sort</h3>
            <p>A model finds each review&apos;s topics.</p>
          </li>
          <li>
            <h3>Compare</h3>
            <p>The days after an update, against the two weeks before.</p>
          </li>
          <li>
            <h3>Write and check</h3>
            <p>An AI drafts the details. Claims that don&apos;t match the data are held back.</p>
          </li>
        </ol>
      </section>

      <section aria-labelledby="checks-title">
        <h2 id="checks-title">Is it working now?</h2>
        <Checks />
        <p className="answer-text">
          {alerts.length === 1
            ? "One alert is open."
            : `${capital(numberWord(alerts.length))} ${alerts.length === 0 ? "alert is" : "alerts are"} open.`}{" "}
          <Link href="/monitoring/" prefetch={false}>
            See every nightly check
          </Link>
        </p>
      </section>

      <section className="proof" aria-label="More about the tests">
        <details>
          <summary>What can&apos;t it tell you?</summary>
          <div className="proof-body">
            <ul className="limits">
              <li>
                <strong>Why the reviews changed.</strong> A report lists what came out around then,
                never a cause.
              </li>
              <li>
                <strong>Small changes.</strong> A move under 5 points is never called clear.
              </li>
              <li>
                <strong>Much about a game that swings by itself.</strong> We see{" "}
                {BEST_SEEN.share}% of the {BEST_SEEN.points}-point drops in {BEST_SEEN.name}, but{" "}
                {WORST_SEEN.share}% in {WORST_SEEN.name}.
              </li>
              <li>
                <strong>Whether one clear change matters by itself.</strong> About 1 in{" "}
                {ONE_ORDINARY_DAY_IN} ordinary days is followed by one too.
              </li>
              <li>
                <strong>What we don&apos;t follow,</strong> like news about the studio or a post
                outside Steam.
              </li>
              <li>
                <strong>How well this works on other games.</strong> These tests use the games the
                rules were chosen on.
              </li>
              <li>
                <strong>What every player thinks.</strong> Only some of them write a review.
              </li>
            </ul>
          </div>
        </details>
        {scores.length > 0 && (
          <details>
            <summary>How good is the model that finds the topics?</summary>
            <div className="proof-body">
              <p className="method-note">
                Its F1 score per topic, on reviews it never trained on. 1 means it always agrees
                with the labels. An AI wrote those labels. No person has checked them, so a score
                says how closely two AI models agree.{" "}
                <a href={EVAL_REPORT_URL}>How the model was evaluated</a>
              </p>
              <ul className="topic-scores">
                {scores.map(([code, f1]) => (
                  <li key={code}>
                    <span>{aspectLabel(code)}</span> <strong>{f1.toFixed(2)}</strong>
                  </li>
                ))}
              </ul>
            </div>
          </details>
        )}
        <details>
          <summary>Where are the full tests?</summary>
          <div className="proof-body">
            <ul className="limits">
              <li>
                <a href={`${FILES}/reports/evals/hidden-drops.md`}>The drops we hid</a>, by size and
                by game.
              </li>
              <li>
                <a href={`${FILES}/evals/dates/about.yaml`}>The dates we check</a>, as daily counts.
                Every change to our rules runs on all {DATES_CHECKED.toLocaleString("en-GB")} of
                them before it goes live.
              </li>
              <li>
                <a href={`${FILES}/reports/evals/new-games.md`}>The rule that named a cause</a>, on
                30 new games.
              </li>
              <li>
                <a href={EVAL_REPORT_URL}>The topic model</a>, topic by topic.
              </li>
            </ul>
          </div>
        </details>
      </section>
    </div>
  );
}

/** The Monitoring page's four questions with their answers; nothing before its first data. */
function Checks() {
  const monitoring = loadMonitoring();
  if (monitoring === null) return null;
  const open = openRuleIds(loadAlerts(), monitoring.rules);
  const rows = [
    [QUESTIONS.data, <DataChip key="data" inputs={dataInputs(monitoring, loadIndex(), open)} />],
    [QUESTIONS.reviews, chip(reviewsAnswer(monitoring, open))],
    [QUESTIONS.model, chip(modelAnswer(monitoring, open))],
    [QUESTIONS.reports, chip(reportsAnswer(monitoring, open))],
  ] as const;
  return (
    <ul className="now-checks">
      {rows.map(([question, answer]) => (
        <li key={question}>
          <span>{question}</span> {answer}
        </li>
      ))}
    </ul>
  );
}

const chip = ({ answer }: Status) => <StatusChip answer={answer} />;
