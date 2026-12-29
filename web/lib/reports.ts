// Plain words for a report's claims: what they rest on, and the verifier's rules.

import { formatCount, formatDate } from "./series";
import type { Patch, PublicReport, ReportClaim } from "./types";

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

/** "2 claims with a number that didn't match the data", in rule order. */
export function withheldLines(withheld: Record<string, number>): string[] {
  return Object.entries(withheld)
    .filter(([, n]) => n > 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([rule, n]) => `${claims(n)} ${WITHHELD_KINDS[rule] ?? "the verifier stopped"}`);
}

/** "from 2,310 reviews": the reviews a claim's figure was computed from. */
export function basisLine(n: number | null | undefined): string | null {
  if (n == null || n <= 0) return null;
  return `from ${formatCount(n)} ${n === 1 ? "review" : "reviews"}`;
}

/** "supported by 1 review" for a claim resting on reviews alone; nothing otherwise. */
export function supportLine(n: number | null): string | null {
  if (n == null || n <= 0) return null;
  return `supported by ${n} ${n === 1 ? "review" : "reviews"}`;
}

export type ClaimGroup = { title: string; claims: ReportClaim[] };

/**
 * The verified claims by what they rest on: a figure, or reviews (only those have a `supported_by`
 * count). The model files its claims under headings of its own (`findings`), which don't show: a
 * claim is checked against the data, and a heading can't be.
 */
export function groupClaims({ claims }: PublicReport): ClaimGroup[] {
  return [
    { title: "The numbers", claims: claims.filter((claim) => claim.supported_by === null) },
    { title: "The reviews", claims: claims.filter((claim) => claim.supported_by !== null) },
  ].filter((group) => group.claims.length > 0);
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

/** The patches whose bundle this report covers, oldest first. */
export function bundlePatches(patches: readonly Patch[], bundleId: string): Patch[] {
  return patches
    .filter((patch) => patch.report === bundleId)
    .sort((a, b) => a.date.localeCompare(b.date));
}

export function reportHref(appid: number, bundleId: string): string {
  return `/games/${appid}/reports/${bundleId}/`;
}
