// Plain words for a report's parts: the verdict's questions, the explanations its claims are filed
// under, and the verifier's rules.

import { formatCount, formatDate } from "./series";
import type { HypothesisCode, Patch, PublicReport, ReportClaim, VerdictLevel } from "./types";

const HYPOTHESIS_ORDER: readonly HypothesisCode[] = ["H1", "H2", "H3", "H4", "H5"];

// The heading over each explanation's claims. It names the subject only: how sure we are is the
// verdict's to say.
export const EXPLANATIONS: Record<HypothesisCode, string> = {
  H1: "The update",
  H2: "A price change or sale",
  H3: "Off-topic reviews or a review bomb",
  H4: "Who reviewed",
  H5: "Noise or the season",
};

// The titles over a verdict's lists, by its level.
export const VERDICT_QUESTIONS: Record<VerdictLevel, { why: string; held: string }> = {
  established: { why: "Why established?", held: "What we can't rule out" },
  likely: { why: "Why likely, and not established?", held: "What holds it back" },
  clear: { why: "Why a clear change?", held: "Why not the update?" },
  none: { why: "Why no clear change?", held: "What holds it back" },
  no_data: { why: "Why can't we tell?", held: "What holds it back" },
};

// What each verifier rule stops, worded to follow "1 claim" or "3 claims". (V6 checked a
// summary that a model wrote; the verdict replaced it.)
const WITHHELD_KINDS: Record<string, string> = {
  V1: "citing evidence the analysis never produced",
  V2: "with a number that didn't match the data",
  V3: "with a quote that didn't match its review",
  V4: "of cause that the estimate didn't support",
  V5: "that implied a cause without an estimate behind it",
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

export function withheldTotal(withheld: Record<string, number>): number {
  return Object.values(withheld).reduce((sum, n) => sum + n, 0);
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

export type FiledClaims = {
  code: HypothesisCode;
  claims: ReportClaim[];
};

/**
 * The verified claims under the explanation each backs, in hypothesis order; a claim filed under
 * two shows under the first. Claims no finding files are returned apart, to show at the end.
 */
export function fileClaims(report: PublicReport): { filed: FiledClaims[]; unfiled: ReportClaim[] } {
  const byId = new Map(report.claims.map((c) => [c.claim_id, c]));
  const placed = new Set<string>();
  const filed: FiledClaims[] = [];
  for (const code of HYPOTHESIS_ORDER) {
    const found: ReportClaim[] = [];
    for (const finding of report.findings.filter((f) => f.hypothesis === code)) {
      for (const id of finding.claim_ids) {
        const claim = byId.get(id);
        if (claim && !placed.has(id)) {
          placed.add(id);
          found.push(claim);
        }
      }
    }
    if (found.length > 0) filed.push({ code, claims: found });
  }
  return { filed, unfiled: report.claims.filter((c) => !placed.has(c.claim_id)) };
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
