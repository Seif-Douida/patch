// Where a game stands: its last 30 days against its own typical month. The page's title follows
// from this and from nothing else (site design, "The title of a game's page").

import { awardsWeekIn, isAwardsDay } from "./awards";
import { addDays, type DateRange } from "./series";
import type { DayPoint } from "./types";

export const MONTH_DAYS = 30;
export const EARLIER_MONTHS = 12;
/** Fewer earlier months than this can't say what is usual. */
export const MIN_MONTHS = 3;
/** A month needs this many reviews to count. */
export const MIN_MONTH_REVIEWS = 100;
/** Points away from the typical month, on the whole percentages the page shows. */
export const AWAY = 5;
export const FAR_AWAY = 15;

export type LevelState = "usual" | "above" | "below" | "far_above" | "far_below" | "new" | "few";

export type Level = {
  state: LevelState;
  now: number | null; // whole percent; null under MIN_MONTH_REVIEWS
  usual: number | null; // whole percent; null under MIN_MONTHS earlier months
  reviews: number; // counted in the last 30 days
  // The awards week inside the last 30 days, with the share they'd have if it counted; null when
  // there is none or the shown number stays the same.
  awards: (DateRange & { share: number }) | null;
};

export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const high = sorted[middle] ?? Number.NaN;
  return sorted.length % 2 ? high : ((sorted[middle - 1] ?? Number.NaN) + high) / 2;
}

function percent(share: number): number {
  return Math.round(share * 100);
}

function stateOf(points: number): LevelState {
  const size = Math.abs(points);
  if (size < AWAY) return "usual";
  if (points > 0) return size >= FAR_AWAY ? "far_above" : "above";
  return size >= FAR_AWAY ? "far_below" : "below";
}

/** The 30 days ending on `end`, or the ones `back` blocks of 30 days before. */
export function monthEndingAt(end: string, back: number): DateRange {
  const to = addDays(end, -MONTH_DAYS * back);
  return { from: addDays(to, 1 - MONTH_DAYS), to };
}

/** The last day with a review: the day a game's 30 days end on. */
export function lastReviewDay(series: readonly DayPoint[]): string | null {
  return series.findLast((day) => day.n > 0)?.date ?? null;
}

export function gameLevel(series: readonly DayPoint[]): Level {
  const reviewed = series.filter((day) => day.n > 0);
  const first = reviewed[0]?.date;
  const end = lastReviewDay(series);
  if (first === undefined || end === null) {
    return { state: "few", now: null, usual: null, reviews: 0, awards: null };
  }

  const pooled = ({ from, to }: DateRange, withAwards = false) => {
    let n = 0;
    let pos = 0;
    for (const day of reviewed) {
      if (day.date < from || day.date > to || (!withAwards && isAwardsDay(day.date))) continue;
      n += day.n;
      pos += day.pos;
    }
    return { n, share: n >= MIN_MONTH_REVIEWS ? pos / n : null };
  };

  const month = monthEndingAt(end, 0);
  const current = pooled(month);
  const earlier: number[] = [];
  for (let back = 1; back <= EARLIER_MONTHS; back += 1) {
    const range = monthEndingAt(end, back);
    // A launch may cut a game's first month short; a month that ends before it isn't one.
    if (range.to < first) break;
    const { share } = pooled(range);
    if (share !== null) earlier.push(share);
  }

  const now = current.share === null ? null : percent(current.share);
  const usual = earlier.length >= MIN_MONTHS ? percent(median(earlier)) : null;
  const young = monthEndingAt(end, MIN_MONTHS).to < first;

  const week = awardsWeekIn(month.from, month.to);
  const lifted = week && now !== null ? pooled(month, true).share : null;
  const share = lifted === null ? null : percent(lifted);

  return {
    state: now === null ? "few" : usual === null ? (young ? "new" : "few") : stateOf(now - usual),
    now,
    usual,
    reviews: current.n,
    awards: week && share !== null && share !== now ? { ...week, share } : null,
  };
}
