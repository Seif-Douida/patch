// The words around a verdict's own sentences: what a page puts first, what each thing that came out
// is called, and an update's row on its game's page. Fixed words, never written by a model.

import { dayName } from "./levelWords";
import type { Around, Patch, PatchVerdict, Verdict, VerdictLevel } from "./types";

/** Under this many points a change is never a clear one (CLEAR_PTS in agent/gate.py). */
export const CLEAR_POINTS = 5;

export function isClear(level: VerdictLevel): boolean {
  return level === "clear" || level === "back";
}

/** The line under the title: since when for a clear change, whose title already says how much. */
export function answerLine(verdict: Verdict): string {
  const [first, usual] = verdict.reasons;
  const parts =
    verdict.level === "clear"
      ? [verdict.started, usual]
      : verdict.level === "back"
        ? [verdict.lede, verdict.started]
        : [verdict.lede, first];
  return parts.filter(Boolean).join(" ");
}

/** How sure we are of a clear change, then what we can't tell. The line has its usual level. */
export function howSure(verdict: Verdict): string[] {
  const reasons = verdict.level === "clear" ? verdict.reasons.slice(0, 1) : verdict.reasons;
  return [...reasons, verdict.limit ?? ""].filter(Boolean);
}

const AROUND_WORDS: Record<Around["kind"], string> = {
  update: "Update",
  hotfix: "Hotfix",
  content: "New content",
  sale: "Steam sale",
  discount: "Discount",
  free_days: "Free to play for a few days",
  free_to_play: "The game goes free to play",
  new_price: "New price",
  awards_week: "Steam Awards week starts",
};

export function aroundWords(item: Around): string {
  if (item.kind === "awards_week" && item.ends) return "Steam Awards week ends";
  const words = AROUND_WORDS[item.kind];
  return item.percent === null ? words : `${words}, ${item.percent}% off`;
}

/** The studio's post, when the game's file has it: a Steam news link ends with the post's id. */
export function postUrl(patches: readonly Patch[], gid: string | null): string | null {
  if (gid === null) return null;
  return patches.find((patch) => patch.url.endsWith(`/${gid}`))?.url ?? null;
}

export const LEVEL_NAMES: Record<VerdictLevel, string> = {
  clear: "Clear change",
  back: "Back to usual",
  none: "No clear change",
  no_data: "Not enough data",
};

/** An update's row: the numbers, and how sure we are of a change. Null before the verdicts. */
export function rowWords(
  verdict: PatchVerdict | null | undefined,
): { change: string | null; level: string } | null {
  if (verdict === undefined) return null; // site data from before the verdicts
  if (verdict === null) return { change: null, level: "Too soon to tell" };
  const { before, after, level } = verdict;
  if (before === null || after === null) return { change: null, level: LEVEL_NAMES[level] };
  const verb = before === after ? "Stayed at" : after < before ? "Fell from" : "Rose from";
  const change = before === after ? `${verb} ${after}%` : `${verb} ${before}% to ${after}%`;
  return { change, level: LEVEL_NAMES[level] };
}

/** "10 August 2026" */
export function fullDay(date: string): string {
  return `${dayName(date)} ${date.slice(0, 4)}`;
}
