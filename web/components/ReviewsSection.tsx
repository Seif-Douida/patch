import type { ReactNode } from "react";

import { QUESTIONS } from "@/lib/answers";
import { TOPIC_COUNT } from "@/lib/aspects";
import { numberWord } from "@/lib/levelWords";
import { checkOf, driftShare, formatPercent, formatValue, normalPoints } from "@/lib/monitoring";
import { formatDate } from "@/lib/series";
import type { DriftPoint, DriftSection, OpenAlert } from "@/lib/types";

import { IssueList, QuestionSection } from "./CheckSummary";
import { REPO_URL } from "./MethodNote";
import { TableView } from "./TableView";

// Section 2 (design M5): one gauge per drift check, from "same as the training data" to its alert
// line. The latest real week is the bar, up to 7 earlier weeks are ticks; the drill's test weeks
// stay off the gauges and go to a sentence and the table.

const TRACK = 300; // the alert line's x; the viewBox leaves room for the chevron past it
const EARLIER = 7;

function GaugeMark({
  share,
  earlier,
  over,
}: {
  share: number;
  earlier: { x: number; title: string }[];
  over: boolean;
}) {
  const bar = Math.min(share, 1) * TRACK;
  return (
    <svg className="gauge-svg" viewBox="0 0 320 30" aria-hidden="true">
      <rect className="gauge-track" x="0" y="12" width={TRACK} height="6" rx="3" />
      {bar > 0 && <rect className="gauge-bar" x="0" y="12" width={bar} height="6" rx="3" />}
      {earlier.map((tick, i) => (
        <line key={i} className="gauge-tick" x1={tick.x} y1="8" x2={tick.x} y2="22">
          <title>{tick.title}</title>
        </line>
      ))}
      <line className="gauge-line" x1={TRACK} y1="4" x2={TRACK} y2="26" />
      {over && <path className="gauge-chevron" d="M305 9 311 15 305 21" />}
    </svg>
  );
}

type Latest = { section: DriftSection; latest: DriftPoint | null; earlier: DriftPoint[] };

function latestOf(section: DriftSection): Latest {
  const points = normalPoints(section);
  return {
    section,
    latest: points.at(-1) ?? null,
    earlier: points.slice(0, -1).slice(-EARLIER),
  };
}

function GaugeRow({ section, latest, earlier }: Latest) {
  const check = checkOf(section.metric);
  const name = (
    <div className="gauge-name">
      <strong>{check.name}</strong>
      <span className="gauge-what">{check.description}</span>
    </div>
  );
  if (latest === null || latest.value === null) {
    return (
      <li className="gauge-row">
        {name}
        <div className="gauge-none">No week checked yet</div>
      </li>
    );
  }
  const { threshold } = section;
  if (threshold === null) {
    return (
      <li className="gauge-row">
        {name}
        <div className="gauge-none">No alert line yet</div>
      </li>
    );
  }
  const share = driftShare(section.metric, latest.value, threshold);
  const over = latest.value > threshold;
  const week = formatDate(latest.window_end);
  const value = formatValue(latest.value, check.digits);
  const line = formatValue(threshold, check.digits);
  const sentence = over
    ? `${check.name}: over its alert line in the week to ${week} (${value} against ${line})`
    : `${check.name}: ${formatPercent(share)} of the way to its alert line in the week to ${week} (${value} against ${line})`;
  const ticks = earlier.flatMap((point) => {
    if (point.value === null) return [];
    const tickShare = driftShare(section.metric, point.value, threshold);
    return [
      {
        x: Math.min(tickShare, 1) * TRACK,
        title: `Week to ${formatDate(point.window_end)}: ${formatPercent(tickShare)} (${formatValue(point.value, check.digits)})`,
      },
    ];
  });
  return (
    <li className="gauge-row" data-over={over ? "true" : undefined}>
      {name}
      <div className="gauge-mark">
        <GaugeMark share={share} earlier={ticks} over={over} />
      </div>
      <div className="gauge-share" aria-hidden="true">
        <span className="gauge-pct">{formatPercent(share)}</span>
        <span className="gauge-of">{over ? "Over its line" : "of the way to its alert line"}</span>
      </div>
      <span className="visually-hidden">{sentence}</span>
    </li>
  );
}

function drillSentence(drift: readonly DriftSection[]): string | null {
  let largest: { ratio: number; name: string; week: string } | null = null;
  for (const section of drift) {
    if (section.threshold === null || section.threshold <= 0) continue;
    for (const point of section.points) {
      if (!point.drill || point.value === null) continue;
      const ratio = point.value / section.threshold;
      if (largest === null || ratio > largest.ratio) {
        largest = { ratio, name: checkOf(section.metric).name, week: point.window_end };
      }
    }
  }
  if (largest === null) return null;
  return (
    `On ${formatDate(largest.week)} we tested the alarm with a week skewed on purpose: ` +
    `${largest.name} reached about ${Math.round(largest.ratio)} times its alert line, which ` +
    "opens an issue. Test weeks aren't drawn above; they're in the table."
  );
}

function WeeksTable({ drift }: { drift: DriftSection[] }) {
  const rows = drift
    .flatMap((section, order) => section.points.map((point) => ({ section, order, point })))
    .sort(
      (a, b) =>
        b.point.window_end.localeCompare(a.point.window_end) ||
        a.order - b.order ||
        Number(a.point.drill) - Number(b.point.drill),
    );
  return (
    <TableView summary="Show the weeks as a table" caption="Drift checks by week">
      <thead>
        <tr>
          <th scope="col">Week to</th>
          <th scope="col">Check</th>
          <th scope="col">Value</th>
          <th scope="col">Alert line</th>
          <th scope="col">Of the way</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ section, point }) => {
          const check = checkOf(section.metric);
          const share =
            point.value === null || section.threshold === null
              ? null
              : driftShare(section.metric, point.value, section.threshold);
          const week = formatDate(point.window_end);
          return (
            <tr key={`${section.rule}-${point.window_end}-${point.drill}`}>
              <td>{point.drill ? `${week} (test)` : week}</td>
              <td>{check.name}</td>
              <td>{formatValue(point.value, check.digits)}</td>
              <td>{formatValue(section.threshold, check.digits)}</td>
              <td>{formatPercent(share)}</td>
            </tr>
          );
        })}
      </tbody>
    </TableView>
  );
}

export function DriftGauges({ drift }: { drift: DriftSection[] }) {
  const latest = drift.map(latestOf);
  const weeks = latest.flatMap(({ latest: point }) => (point === null ? [] : [point.window_end]));
  const newest = weeks.length > 0 ? weeks.reduce((a, b) => (a > b ? a : b)) : null;
  const drill = drillSentence(drift);
  return (
    <>
      <ul className="gauges">
        {latest.map((row) => (
          <GaugeRow key={row.section.rule} {...row} />
        ))}
      </ul>
      {newest !== null && (
        <ul className="strip-legend gauge-legend">
          <li>
            <span className="legend-swatch legend-bar" aria-hidden="true" />
            Week to {formatDate(newest)}
          </li>
          <li>
            <span className="legend-swatch legend-tick" aria-hidden="true" />
            Earlier weeks
          </li>
          <li>
            <span className="legend-swatch legend-line" aria-hidden="true" />
            Alert line
          </li>
        </ul>
      )}
      {drill !== null && <p className="section-text drill-note">{drill}</p>}
      {drift.some((section) => section.points.length > 0) && <WeeksTable drift={drift} />}
    </>
  );
}

export function ReviewsSection({
  chip,
  drift,
  trainedOn,
  issues,
}: {
  chip: ReactNode;
  drift: DriftSection[];
  trainedOn: string | null;
  issues: OpenAlert[];
}) {
  const trained = trainedOn === null ? "" : ` It was trained on ${trainedOn}.`;
  return (
    <QuestionSection id="reviews" question={QUESTIONS.reviews} chip={chip}>
      <p className="section-text">
        A small model finds what each review is about (performance, bugs, monetization and{" "}
        {numberWord(TOPIC_COUNT - 3)} more).{trained} If the reviews change, with a new language,
        longer reviews or new topics, it may read them less well. Five checks compare each
        week&apos;s reviews with the ones it learned from. Each has an alert line that a normal week
        crossed in only 2 of the last 156 weeks. Crossing it opens an issue and starts a retrain.
      </p>
      <IssueList alerts={issues} label="Open issues" />
      <DriftGauges drift={drift} />
      <p className="method-note">
        How they&apos;re measured: Languages and Review length are the population stability index
        (PSI) of the week against the training data; Overall wording is the ROC AUC of a classifier telling
        the week&apos;s e5 embeddings from the training data&apos;s (0.5: it can&apos;t); Topics
        mentioned is the largest change in a topic&apos;s predicted share, in points; Unsure calls
        is the change in the share of probabilities within 0.1 of their threshold. Each alert line
        is the 99th percentile of 156 past weeks.{" "}
        <a href={`${REPO_URL}/blob/main/reports/monitoring/calibration.md`}>
          How the alert lines were set
        </a>
      </p>
    </QuestionSection>
  );
}
