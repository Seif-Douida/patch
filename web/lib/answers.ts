// The Monitoring page's four answers (design M3): each question gets "Yes", "No" or "Can't tell
// yet" and one line, from monitoring.json, the open issues and, for freshness, the clock.
// An open issue counts only when its title is exactly its rule's title (the alert code titles
// them so); "[drill] ..." issues and issues opened by hand change no answer.

import {
  checkOf,
  driftShare,
  formatPercent,
  formatValue,
  isOtherLabeller,
  modelName,
  normalPoints,
} from "./monitoring";
import { formatDate } from "./series";
import type { AlertRule, MonitoringFile, OpenAlert, PipelineRun, SiteIndex } from "./types";

export type Answer = "yes" | "no" | "unknown";
export type Status = { answer: Answer; line: string };

export const ANSWER_WORDS: Record<Answer, string> = {
  yes: "Yes",
  no: "No",
  unknown: "Can't tell yet",
};

export const QUESTIONS = {
  data: "Is the data up to date?",
  reviews: "Do new reviews still look like the ones the model learned from?",
  model: "Does the model read reviews as well as when it was trained?",
  reports: "Do the reports' claims pass the fact check?",
} as const;

export type Question = keyof typeof QUESTIONS;

const STALE_HOURS = 60;
const VERIFIER_FLOOR = 0.8;
const VERIFIER_REPORTS = 10;
const WEEK_DAYS = 14; // a drift or agreement week older than this, before the data's time, is too old
const DAY_MS = 86_400_000;
const HOUR_MS = 3_600_000;

const COUNT_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];

/** The rules with an open issue titled exactly like them, in the rules' order. */
export function openRuleIds(alerts: readonly OpenAlert[], rules: readonly AlertRule[]): string[] {
  const titles = new Set(alerts.map((alert) => alert.title));
  return rules.filter((rule) => titles.has(rule.title)).map((rule) => rule.id);
}

function threshold(rules: readonly AlertRule[], id: string): number | null {
  return rules.find((rule) => rule.id === id)?.threshold ?? null;
}

export function staleHours(rules: readonly AlertRule[]): number {
  return threshold(rules, "data_stale") ?? STALE_HOURS;
}

export function verifierThreshold(rules: readonly AlertRule[]): number {
  return threshold(rules, "verifier_dropped") ?? VERIFIER_FLOOR;
}

/** "A", "A and B", "A, B and C". */
function joinNames(names: readonly string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

// Plain data, so the page can hand it to the client component that reads the clock.
export type DataInputs = {
  runs: PipelineRun[];
  generatedAt: string;
  dataVersion: number;
  staleHours: number;
  open: string[];
};

export function dataInputs(
  monitoring: MonitoringFile,
  index: Pick<SiteIndex, "generated_at" | "data_version">,
  open: string[],
): DataInputs {
  return {
    runs: monitoring.pipeline,
    generatedAt: index.generated_at,
    dataVersion: index.data_version,
    staleHours: staleHours(monitoring.rules),
    open,
  };
}

function nightsBefore(runs: readonly PipelineRun[], dataVersion: number): string {
  const before = runs.filter((run) => run.run_id < dataVersion);
  const succeeded = before.filter((run) => run.status === "succeeded").length;
  if (before.length === 0) return "";
  if (before.length === 1) {
    return ` The night before it ${succeeded === 1 ? "succeeded" : "failed"}.`;
  }
  if (succeeded === before.length) return ` All ${before.length} nights before it succeeded.`;
  return ` ${succeeded} of the ${before.length} nights before it succeeded.`;
}

/** `now` is null at build time: only the open issues decide; the browser adds the clock. */
export function dataAnswer(inputs: DataInputs, now: Date | null): Status {
  const day = formatDate(inputs.generatedAt.slice(0, 10));
  const stale: Status = {
    answer: "no",
    line: `Nothing new since ${day}; nights run every other day.`,
  };
  if (inputs.open.includes("nightly_failed")) {
    return { answer: "no", line: "A night failed; its issue is open below." };
  }
  if (inputs.open.includes("data_stale")) return stale;
  if (now !== null) {
    // A clock behind the data's time gives a negative age: fresh.
    const age = (now.getTime() - Date.parse(inputs.generatedAt)) / HOUR_MS;
    if (age > inputs.staleHours) return stale;
  }
  return {
    answer: "yes",
    line: `The last night ran on ${day} and published this page.${nightsBefore(inputs.runs, inputs.dataVersion)}`,
  };
}

function newestWeek(weeks: readonly string[]): string {
  return weeks.reduce((a, b) => (a > b ? a : b));
}

function daysBetween(earlier: string, later: string): number {
  return (Date.parse(later.slice(0, 10)) - Date.parse(earlier.slice(0, 10))) / DAY_MS;
}

export function reviewsAnswer(monitoring: MonitoringFile, open: readonly string[]): Status {
  // Each check uses its own latest real week.
  const latest = monitoring.drift.map((section) => {
    const points = normalPoints(section);
    return { section, point: points.at(-1) ?? null };
  });
  const weeks = latest.flatMap(({ point }) => (point === null ? [] : [point.window_end]));
  const newest = weeks.length > 0 ? formatDate(newestWeek(weeks)) : "";
  const over = latest.filter(
    ({ section, point }) =>
      point !== null &&
      point.value !== null &&
      section.threshold !== null &&
      point.value > section.threshold,
  );
  if (over.length > 0) {
    const names = joinNames(over.map(({ section }) => checkOf(section.metric).name));
    const whose = over.length === 1 ? "its" : "their";
    return {
      answer: "no",
      line: `In the week to ${newest}, ${names} crossed ${whose} alert line.`,
    };
  }
  if (open.some((id) => id.startsWith("drift_"))) {
    return { answer: "no", line: "A drift issue is open." };
  }
  if (weeks.length === 0) return { answer: "unknown", line: "No weekly check yet." };
  if (monitoring.drift.some((section) => section.threshold === null)) {
    return { answer: "unknown", line: "Not every check has an alert line yet." };
  }
  // As for the model: weekly checks can stop while the nights go on.
  if (daysBetween(newestWeek(weeks), monitoring.generated_at) > WEEK_DAYS) {
    return { answer: "unknown", line: `No week has been checked since ${newest}.` };
  }
  const shares = latest.flatMap(({ section, point }) =>
    point === null || point.value === null || section.threshold === null
      ? []
      : [
          {
            name: checkOf(section.metric).name,
            share: driftShare(section.metric, point.value, section.threshold),
          },
        ],
  );
  const closest = shares.reduce((a, b) => (b.share > a.share ? b : a));
  const count = shares.length;
  const all =
    count === 1
      ? "the one check was under its alert line"
      : `all ${COUNT_WORDS[count] ?? count} checks were under their alert lines`;
  return {
    answer: "yes",
    line: `In the week to ${newest}, ${all}; the closest was ${closest.name}, at ${formatPercent(closest.share)} of the way.`,
  };
}

/** The agreement alert's line: the agreement when trained minus the rule's threshold. */
export function agreementFloor(agreement: MonitoringFile["agreement"]): number | null {
  if (agreement.reference === null || agreement.threshold === null) return null;
  return agreement.reference - agreement.threshold;
}

export function retrainSentence(retrain: MonitoringFile["retrain"]): string {
  const { last_request: request, last_decision: decision } = retrain;
  // A request newer than the last decision is still waiting for its own.
  const pending =
    request !== null &&
    (decision === null || (request.date ?? "") > (decision.date ?? ""));
  if (pending) {
    const when = request.date === null ? "" : ` on ${formatDate(request.date)}`;
    return `A retrain was asked for${when}; no decision yet.`;
  }
  if (decision === null) return "No retrain yet.";
  const when = decision.date === null ? "Retrained" : `Retrained on ${formatDate(decision.date)}`;
  if (decision.decision === "keep") return `${when}; the current model was kept.`;
  if (decision.decision === "promote") {
    return `${when}; a new model was proposed as a pull request.`;
  }
  return `${when}.`;
}

function modelStatus(monitoring: MonitoringFile, open: readonly string[]): Status {
  const { agreement } = monitoring;
  const weeks = [...agreement.weeks].sort((a, b) => a.window_end.localeCompare(b.window_end));
  const latest = weeks.at(-1) ?? null;
  const floor = agreementFloor(agreement);
  // ADR-025: a week labelled by another model than the reference's is never compared with it.
  const other = latest !== null && isOtherLabeller(latest, agreement);
  if (latest !== null && !other && floor !== null && latest.hi !== null && latest.hi < floor) {
    return {
      answer: "no",
      line: `Agreement dropped in the week to ${formatDate(latest.window_end)}: ${formatValue(latest.value, 2)} against ${formatValue(agreement.reference, 2)} when it was trained.`,
    };
  }
  if (open.includes("agreement_dropped")) {
    return { answer: "no", line: "An agreement issue is open." };
  }
  if (latest === null) return { answer: "unknown", line: "No week has been checked yet." };
  if (floor === null) {
    return { answer: "unknown", line: "Its agreement when trained isn't recorded yet." };
  }
  if (other) {
    const labeller = modelName(agreement.reference_labeller);
    return { answer: "unknown", line: `No week labelled by ${labeller} has been checked yet.` };
  }
  if (
    open.includes("teacher_unavailable") ||
    daysBetween(latest.window_end, monitoring.generated_at) > WEEK_DAYS
  ) {
    return {
      answer: "unknown",
      line: `No week has been checked since ${formatDate(latest.window_end)}.`,
    };
  }
  const checked = latest.n === null ? "" : ` (${latest.n} reviews checked)`;
  return {
    answer: "yes",
    line: `No clear drop in the week to ${formatDate(latest.window_end)}${checked}.`,
  };
}

export function modelAnswer(monitoring: MonitoringFile, open: readonly string[]): Status {
  const status = modelStatus(monitoring, open);
  return { ...status, line: `${status.line} ${retrainSentence(monitoring.retrain)}` };
}

export function reportsAnswer(monitoring: MonitoringFile, open: readonly string[]): Status {
  const { recent, nights } = monitoring.online;
  const floor = verifierThreshold(monitoring.rules);
  if (recent !== undefined && recent !== null && recent.pass_rate < floor) {
    return {
      answer: "no",
      line: `Only ${formatPercent(recent.pass_rate)} of the claims drafted for the last ${recent.reports} reports passed the fact check; the alert line is ${formatPercent(floor)}.`,
    };
  }
  if (open.includes("verifier_dropped")) {
    return { answer: "no", line: "A fact-check issue is open." };
  }
  if (recent === null) {
    return {
      answer: "unknown",
      line: `Fewer than ${VERIFIER_REPORTS} reports have been checked so far.`,
    };
  }
  if (recent === undefined) {
    // Data exported before the pooled rate existed: the last night with reports stands in.
    const checked = nights
      .filter((night) => (night.reports ?? 0) > 0 && night.pass_rate !== null)
      .sort((a, b) => a.date.localeCompare(b.date));
    const last = checked.at(-1) ?? null;
    if (last === null) return { answer: "unknown", line: "No report has been checked yet." };
    return {
      answer: "yes",
      line: `${formatPercent(last.pass_rate)} of the claims drafted on ${formatDate(last.date)} passed the fact check.`,
    };
  }
  return {
    answer: "yes",
    line: `${formatPercent(recent.pass_rate)} of the claims drafted for the last ${recent.reports} reports passed the fact check. The others were withheld before publishing.`,
  };
}
