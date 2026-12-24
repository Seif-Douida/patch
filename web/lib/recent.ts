// The one picture of a game's page: its share over the last four calendar months, worked out while
// the site is built. Positions are percentages of the picture's width.

import { awardsWeekIn, isAwardsDay } from "./awards";
import { lastReviewDay, median } from "./level";
import { dayName, dayRange } from "./levelWords";
import {
  addDays,
  type DateRange,
  fillDays,
  formatShare,
  monthLabel,
  type SharePoint,
} from "./series";
import type { DayPoint } from "./types";

/** Under this many reviews on a typical day, single days are mostly noise. */
export const MIN_DAILY_REVIEWS = 50;
/** A point needs this many reviews; under it the line has a gap. */
export const MIN_POINT_REVIEWS = 10;
const SMOOTH_DAYS = 7;
const MONTHS_BEFORE = 3;

export type RecentShare = DateRange & {
  full: boolean; // all four months; false when the first reviews are more recent
  points: SharePoint[]; // one per calendar day
  daily: boolean; // each day's own share, or the share of the seven days up to it
  months: { label: string; at: number }[];
  awards: { left: number; width: number } | null;
  description: string;
};

function firstOfMonth(date: string, back: number): string {
  const [year = 0, month = 1] = date.split("-").map(Number);
  return new Date(Date.UTC(year, month - 1 - back, 1)).toISOString().slice(0, 10);
}

export function recentShare(series: readonly DayPoint[]): RecentShare | null {
  const to = lastReviewDay(series);
  const launch = series.find((day) => day.n > 0)?.date;
  if (to === null || launch === undefined) return null;
  const start = firstOfMonth(to, MONTHS_BEFORE);
  const from = launch > start ? launch : start;

  const all = fillDays(series).filter((day) => day.date >= launch && day.date <= to);
  const shown = all.filter((day) => day.date >= from);
  const daily = median(shown.map((day) => day.n)) >= MIN_DAILY_REVIEWS;

  const points = shown.map(({ date }) => {
    const first = daily ? date : addDays(date, 1 - SMOOTH_DAYS);
    // The awards week and the days around it are never pooled together.
    const span = all.filter(
      (day) => day.date >= first && day.date <= date && isAwardsDay(day.date) === isAwardsDay(date),
    );
    const n = span.reduce((sum, day) => sum + day.n, 0);
    const pos = span.reduce((sum, day) => sum + day.pos, 0);
    return { date, share: n >= MIN_POINT_REVIEWS ? pos / n : null };
  });
  const drawn = points.filter((p): p is { date: string; share: number } => p.share !== null);
  const [head] = drawn;
  const tail = drawn.at(-1);
  if (!head || !tail) return null;

  const lowest = drawn.reduce((low, p) => (p.share < low.share ? p : low));
  const highest = drawn.reduce((high, p) => (p.share > high.share ? p : high));
  const week = awardsWeekIn(from, to);
  const inWeek = week ? shown.filter((d) => d.date >= week.from && d.date <= week.to).length : 0;

  return {
    from,
    to,
    full: from === start,
    points,
    daily,
    months: shown.flatMap(({ date }, i) =>
      date.endsWith("-01")
        ? [{ label: monthLabel(date), at: (100 * i) / shown.length }]
        : [],
    ),
    awards: week
      ? {
          left: (100 * shown.findIndex((day) => day.date >= week.from)) / shown.length,
          width: (100 * inWeek) / shown.length,
        }
      : null,
    description:
      `From ${dayRange({ from, to }, true)}, the share went from ${formatShare(head.share)} to ` +
      `${formatShare(tail.share)}. Its lowest point was ${formatShare(lowest.share)}, on ` +
      `${dayName(lowest.date)}, and its highest ${formatShare(highest.share)}, on ` +
      `${dayName(highest.date)}.`,
  };
}
