// The weeks Steam Awards nominations open. A review earns part of a badge then, so almost every
// game's share rises and falls back (35 of 38 game-weeks since 2024, by 7 points at the median).
// These days never count in a game's level; the pages name the week instead (site design, 24 Dec).

import type { DateRange } from "./series";

export const AWARDS_WEEKS: readonly DateRange[] = [
  { from: "2024-11-27", to: "2024-12-04" },
  { from: "2025-11-24", to: "2025-12-01" },
  { from: "2026-11-23", to: "2026-11-30" },
];

/** The latest awards week with a day between `from` and `to`. */
export function awardsWeekIn(from: string, to: string): DateRange | null {
  return AWARDS_WEEKS.findLast((week) => week.from <= to && week.to >= from) ?? null;
}

export function isAwardsDay(date: string): boolean {
  return awardsWeekIn(date, date) !== null;
}
