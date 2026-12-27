// The Monitoring page's words and numbers (design M4-M8): what each check is called, how its
// values are written, and the sentences the sections read.

import { formatDate } from "./series";
import type {
  AgreementWeek,
  DriftPoint,
  DriftSection,
  MonitoringFile,
  OnlineNight,
  PipelineRun,
} from "./types";

export const ISSUES_URL = "https://github.com/Seif-Douida/patch/issues";

type Check = { name: string; description: string; digits: number; base: number };

// Each weekly drift check, in the words the page uses (design M5). `base` is the value of a week
// that matches the training data: 0.5 for a classifier that can't tell the two apart.
export const CHECKS: Record<string, Check> = {
  language_psi: {
    name: "Languages",
    description: "Which languages the reviews are in.",
    digits: 3,
    base: 0,
  },
  length_psi: { name: "Review length", description: "How long the reviews are.", digits: 3, base: 0 },
  embedding_auc: {
    name: "Topics",
    description:
      "How easily a model can tell this week's reviews from the ones it learned from.",
    digits: 3,
    base: 0.5,
  },
  aspect_max_change: {
    name: "Aspects mentioned",
    description: "The biggest change in how often an aspect, like bugs, comes up.",
    digits: 1,
    base: 0,
  },
  uncertain_change: {
    name: "Unsure calls",
    description: "How often the model is unsure whether a review mentions an aspect.",
    digits: 1,
    base: 0,
  },
};

export function checkOf(metric: string): Check {
  return CHECKS[metric] ?? { name: metric, description: "", digits: 3, base: 0 };
}

/** How far a week is from the training data towards its alert line: 0 the same, 1 on the line. */
export function driftShare(metric: string, value: number, threshold: number): number {
  const { base } = checkOf(metric);
  const span = threshold - base;
  if (span <= 0) return 0;
  return Math.max(0, (value - base) / span);
}

/** The real weeks with a value, oldest first: the acceptance drill's weeks are left out. */
export function normalPoints(section: DriftSection): DriftPoint[] {
  return section.points
    .filter((point) => !point.drill && point.value !== null)
    .sort((a, b) => a.window_end.localeCompare(b.window_end));
}

export function formatValue(value: number | null, digits = 3): string {
  return value === null ? "–" : value.toFixed(digits);
}

export function formatPercent(value: number | null): string {
  return value === null ? "–" : `${Math.round(value * 100)}%`;
}

export function dayOf(iso: string | null): string | null {
  return iso === null ? null : iso.slice(0, 10);
}

export function formatMinutes(seconds: number | null): string | null {
  return seconds === null ? null : `${Math.max(1, Math.round(seconds / 60))} min`;
}

export function runLabel(run: PipelineRun): string {
  const day = dayOf(run.started_at);
  const when = day === null ? "" : `, ${formatDate(day)}`;
  const took = formatMinutes(run.duration_s);
  const verb = run.status === "succeeded" ? "in" : "after";
  return `Night ${run.run_id}${when}: ${run.status}${took === null ? "" : ` ${verb} ${took}`}`;
}

/** "20261012T223218Z" to "12 Oct 2026". */
export function trainedOn(modelVersion: string): string | null {
  const match = /^(\d{4})(\d{2})(\d{2})T/.exec(modelVersion);
  return match ? formatDate(`${match[1]}-${match[2]}-${match[3]}`) : null;
}

/** "faithfulness" to "Faithfulness", "answers_question" to "Answers question". */
export function scoreName(key: string): string {
  const words = key.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** How long the last 10 succeeded nights took, in whole minutes; null without one. */
export function durationSentence(runs: readonly PipelineRun[]): string | null {
  const minutes = runs
    .filter((run) => run.status === "succeeded" && run.duration_s !== null)
    .sort((a, b) => a.run_id - b.run_id)
    .slice(-10)
    .map((run) => Math.max(1, Math.round((run.duration_s ?? 0) / 60)));
  if (minutes.length === 0) return null;
  const low = Math.min(...minutes);
  const high = Math.max(...minutes);
  const unit = high === 1 ? "minute" : "minutes";
  if (minutes.length === 1) return `The last night took ${high} ${unit}.`;
  const took = low === high ? `about ${high}` : `${low} to ${high}`;
  return `The last ${minutes.length} nights took ${took} ${unit}.`;
}

type DataCheck = { name: string; meaning: string };

// Each data check a night records (ops.data_quality_result), in plain words (design M4).
export const DATA_CHECKS: Record<string, DataCheck> = {
  qdrant_mismatch: {
    name: "Search index out of step",
    meaning:
      "A few reviews in the search index differed from the database, under the alert line",
  },
  report_basic: {
    name: "Report written without the LLM",
    meaning: "Gemini didn't answer, so a report was written from the numbers alone",
  },
  reports_skipped: {
    name: "Reports skipped",
    meaning: "Writing the night's reports failed, so they waited for the next night",
  },
  reports_failed: {
    name: "Reports failed",
    meaning: "Some of the night's reports couldn't be written",
  },
  report_failed: {
    name: "A report failed",
    meaning: "One report couldn't be written, so it waited for the next night",
  },
  bundle_skipped: {
    name: "Report data not rebuilt",
    meaning: "The data the reports are written from couldn't be rebuilt, so the reports waited",
  },
  agent_data_skipped: {
    name: "Ask's data not updated",
    meaning: "The data Ask answers from couldn't be updated, so it kept the night before's",
  },
  game_failed: {
    name: "A game wasn't updated",
    meaning: "Fetching or processing one game failed, so its data waited for the next night",
  },
  prices_unavailable: {
    name: "Prices unavailable",
    meaning: "Steam's prices couldn't be fetched, so that day has a gap",
  },
  price_unavailable: {
    name: "A price missing",
    meaning: "Steam's store gave no price for one game that night",
  },
  events_skipped: {
    name: "Other events not read",
    meaning: "The free weekends and prices the studios announce couldn't be read that night",
  },
  mentions_skipped: {
    name: "Mentions not counted",
    meaning: "How many reviews mention an update couldn't be counted, so the count waited",
  },
  verdicts_skipped: {
    name: "Verdicts not updated",
    meaning: "The site kept the verdicts its reports were written with",
  },
  said_skipped: {
    name: "What players say not updated",
    meaning: "Counting the complaints failed, so new falls waited for the next night",
  },
  said_failed: {
    name: "Complaints of one fall not counted",
    meaning: "The complaints of one fall couldn't be counted, so it waited for the next night",
  },
  said_not_shown: {
    name: "What players say not shown",
    meaning: "The stored sentences couldn't be read, so the reports went out without them",
  },
  effects_skipped: {
    name: "Patch estimates not updated",
    meaning: "The patches couldn't be re-estimated that night, so the night before's estimates stayed",
  },
  effects_bundle_failed: {
    name: "A patch not re-estimated",
    meaning: "Estimating one patch's effect failed; the others went on",
  },
  index_skipped: {
    name: "Search index not updated",
    meaning: "The search index couldn't be updated that night",
  },
  scoring_skipped: {
    name: "New reviews not read",
    meaning: "The model couldn't read the night's new reviews, so they waited for the next night",
  },
  backfill_stopped: {
    name: "Older reviews stopped",
    meaning: "Steam refused more older reviews that night; fetching resumed the next night",
  },
  backfill_cut_short: {
    name: "Older reviews cut short",
    meaning: "Steam ended a window of older reviews early; fetching resumed the next night",
  },
  counts_stopped: {
    name: "Review counts stopped",
    meaning: "Steam refused more daily review counts that night; they resumed the next night",
  },
  schema_drift: {
    name: "Steam's format changed",
    meaning: "Steam's reviews came with fields PatchPulse doesn't know",
  },
  invalid_review: {
    name: "Unusable reviews",
    meaning: "Some reviews from Steam lacked what PatchPulse needs, so they were left out",
  },
  invalid_news: {
    name: "Unusable posts",
    meaning: "Some of a studio's posts on Steam lacked what PatchPulse needs, so they were left out",
  },
  topics_pending: {
    name: "Site waited for new topics",
    meaning: "Reviews still had to be read with the new topics, so the site kept its last version",
  },
  spotcheck_failed: {
    name: "Spot-check failed",
    meaning: "The large language model's labels couldn't be collected that night",
  },
  monitor_failed: {
    name: "Drift check failed",
    meaning: "The week's comparison with the training data couldn't be made",
  },
  online_eval_failed: {
    name: "Report check failed",
    meaning: "The night's reports couldn't be judged",
  },
  monitoring_export_failed: {
    name: "This page not updated",
    meaning: "The night couldn't write this page's numbers, so it kept the night before's",
  },
  cursor_repeat: {
    name: "Steam repeated a page",
    meaning: "Steam sent the same page of reviews twice, so fetching that game stopped",
  },
};

export type DataCheckRow = { check: string; name: string; meaning: string; count: number };

/** One row per check, its severities summed, the most frequent first. */
export function dataCheckRows(rows: MonitoringFile["data_quality"]): DataCheckRow[] {
  const counts = new Map<string, number>();
  for (const row of rows) counts.set(row.check, (counts.get(row.check) ?? 0) + row.count);
  return [...counts]
    .map(([check, count]) => ({
      check,
      count,
      ...(DATA_CHECKS[check] ?? { name: check.replaceAll("_", " "), meaning: "" }),
    }))
    .sort((a, b) => b.count - a.count || a.check.localeCompare(b.check));
}

const RETRAIN_REASONS: Record<string, string> = {
  monthly: "monthly",
  drift: "after a drift alert",
};

/** The last retrain in words (design M6). Its reason is the same day's request's. */
export function retrainDecision(retrain: MonitoringFile["retrain"]): string {
  const { last_request: request, last_decision: decision } = retrain;
  const reasonOf = (reason: string) => ` (${RETRAIN_REASONS[reason] ?? reason})`;
  if (request !== null && (decision === null || (request.date ?? "") > (decision.date ?? ""))) {
    const when = request.date === null ? "" : ` on ${formatDate(request.date)}`;
    return `A retrain was asked for${when}${reasonOf(request.reason)}; no decision yet.`;
  }
  if (decision === null) return "No retrain yet.";
  const day = decision.date === null ? "The last retrain" : formatDate(decision.date);
  const reason =
    request !== null && request.date === decision.date ? reasonOf(request.reason) : "";
  if (decision.decision === "promote") {
    return `${day}${reason}: the new model passed every check and was proposed as a pull request.`;
  }
  const gain = decision.recent_gain;
  const scored =
    gain === null || decision.n === null
      ? "The new one didn't pass every check."
      : `The new one scored ${gain >= 0 ? "+" : ""}${gain.toFixed(3)} on ${decision.n} recent reviews and didn't pass every check.`;
  return `${day}${reason}: kept the current model. ${scored}`;
}

// Why the verifier withheld a claim, per rule (design M7), in the rules' order.
export const WITHHELD_WORDS: Record<string, string> = {
  V1: "Cited data it hadn't fetched",
  V2: "A number didn't match the data",
  V3: "A quote didn't match the review",
  V4: "Named a cause",
  V5: "Used causal words in a descriptive claim",
  V6: "The summary didn't match the checked claims",
  V7: "Repeated a review's words",
  reworded: 'Reworded to drop "caused"',
};

/** "A number didn't match the data (2); Reworded to drop "caused" (1)": V order, then reworded. */
export function withheldLine(night: OnlineNight): string {
  const known = Object.keys(WITHHELD_WORDS).filter((rule) => rule !== "reworded");
  const rules = Object.keys(night.withheld).sort((a, b) => {
    const at = (rule: string) => (known.includes(rule) ? known.indexOf(rule) : known.length);
    return at(a) - at(b) || a.localeCompare(b);
  });
  const parts = rules
    .filter((rule) => (night.withheld[rule] ?? 0) > 0)
    .map((rule) => `${WITHHELD_WORDS[rule] ?? rule} (${night.withheld[rule]})`);
  if (night.reworded > 0) parts.push(`${WITHHELD_WORDS.reworded} (${night.reworded})`);
  return parts.join("; ");
}

/** The claims that passed, reworded ones included: "2 of 4", or a percent for older data. */
export function passedOf(night: OnlineNight): string {
  if (night.pass_rate === null) return "–";
  if (night.claims === undefined || night.claims === null) return formatPercent(night.pass_rate);
  if (night.claims <= 0) return "–";
  return `${Math.round(night.pass_rate * night.claims)} of ${night.claims}`;
}

const JUDGE_NAMES: Record<string, string> = {
  citation_support: "Cited reviews support the claim (judge)",
  figure_faithfulness: "Cited figures described correctly (judge)",
};

export function judgeName(key: string): string {
  return JUDGE_NAMES[key] ?? `${scoreName(key)} (judge)`;
}

// ADR-025: who labels the spot-check and who judges the reports. Files from before Dec 2026 name
// no one: it was Gemma 4 31B, on the friend's server or Google's copy.
const GEMMA = "Gemma 4 31B";
const MODEL_NAMES: Record<string, string> = {
  "gemma-31b": GEMMA,
  "gemma-4-31b-it": GEMMA,
  "gemma-4-31b": GEMMA,
  "gemini-decision-1": "Gemini Decision 1",
  "gemini-decision-2": "Gemini Decision 2",
};

export function modelName(id: string | null | undefined): string {
  if (id === null || id === undefined) return GEMMA;
  return MODEL_NAMES[id] ?? id;
}

/** A week labelled by another model than the reference's: never compared with its line. */
export function isOtherLabeller(
  week: AgreementWeek,
  agreement: MonitoringFile["agreement"],
): boolean {
  return modelName(week.labeller) !== modelName(agreement.reference_labeller);
}

/** "Labelled by Gemma 4 31B until the week ending 6 Dec 2026; by Gemini Decision 1 since." */
export function labellerLine(agreement: MonitoringFile["agreement"]): string | null {
  const weeks = [...agreement.weeks].sort((a, b) => a.window_end.localeCompare(b.window_end));
  for (let i = weeks.length - 1; i > 0; i -= 1) {
    const before = weeks[i - 1] as AgreementWeek;
    const after = weeks[i] as AgreementWeek;
    if (modelName(before.labeller) !== modelName(after.labeller)) {
      const latest = weeks.at(-1) as AgreementWeek;
      const until = formatDate(before.window_end);
      return `Labelled by ${modelName(before.labeller)} until the week ending ${until}; by ${modelName(latest.labeller)} since.`;
    }
  }
  return null;
}

/** Who judged a night: "–" when nobody did; a judged night from before Dec 2026 was Gemma's. */
export function judgedBy(night: OnlineNight): string {
  const { model, scores } = night.judge;
  if (model === null) return "–";
  if (model === undefined) return Object.keys(scores).length > 0 ? GEMMA : "–";
  return modelName(model);
}
