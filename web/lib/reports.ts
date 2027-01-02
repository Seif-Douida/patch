// Plain words for a report's claims: what they rest on, and the verifier's rules.

import { formatCount, formatDate } from "./series";
import type { PublicReport, ReportClaim } from "./types";

// What each verifier rule stops, worded to follow "1 claim" or "3 claims". (V6 checked a
// summary that a model wrote; the verdict replaced it.)
const WITHHELD_KINDS: Record<string, string> = {
  V1: "citing evidence the analysis never produced",
  V2: "with a number that didn't match the data",
  V3: "with a quote that didn't match its review",
  V4: "that named a cause",
  V5: "that implied a cause",
  V7: "that repeated a review's own words",
};

function claims(n: number): string {
  return `${n} ${n === 1 ? "claim" : "claims"}`;
}

/**
 * "2 claims with a number that didn't match the data", in rule order, then those the page itself
 * leaves out (`countedClaims`).
 */
export function withheldLines({ withheld, claims: verified }: PublicReport): string[] {
  const lines = Object.entries(withheld)
    .filter(([, n]) => n > 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([rule, n]) => `${claims(n)} ${WITHHELD_KINDS[rule] ?? "the verifier stopped"}`);
  const uncounted = verified.length - countedClaims(verified).length;
  if (uncounted === 0) return lines;
  return [...lines, `${claims(uncounted)} that rested on a few reviews, not on a count`];
}

/** "from 2,310 reviews": the reviews a claim's figure was computed from. */
export function basisLine(n: number | null | undefined): string | null {
  if (n == null || n <= 0) return null;
  return `from ${formatCount(n)} ${n === 1 ? "review" : "reviews"}`;
}

/**
 * The claims a page shows: those resting on a figure. The others (only they have a `supported_by`)
 * rest on reviews the model picked from a search, usually 1 or 2. Their quotes are checked, but
 * they don't show how common a complaint is. The model's own headings (`findings`) don't show
 * either: a claim is checked against the data, and a heading can't be.
 */
export function countedClaims(verified: readonly ReportClaim[]): ReportClaim[] {
  return verified.filter((claim) => claim.supported_by === null);
}

/** "2 Jul to 15 Jul 2026", or with both years when they differ. */
export function formatRange(start: string, end: string): string {
  const [first, last] = [formatDate(start), formatDate(end)];
  if (start.slice(0, 4) !== end.slice(0, 4)) return `${first} to ${last}`;
  return `${first.slice(0, -5)} to ${last}`;
}

/** "a", "a and b", "a, b and c". */
export function joinWords(words: readonly string[]): string {
  if (words.length <= 1) return words.join("");
  return `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}

/** The models that wrote the report, each once, in the order the steps used them. */
export function modelNames(report: PublicReport): string[] {
  return [...new Set(Object.values(report.model_ids))];
}

export function reportHref(appid: number, bundleId: string): string {
  return `/games/${appid}/reports/${bundleId}/`;
}
