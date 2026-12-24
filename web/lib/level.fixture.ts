import { addDays } from "./series";
import type { DayPoint } from "./types";

/** One day of reviews; the share follows from its counts. */
export function reviewDay(date: string, n: number, pos: number): DayPoint {
  const share = n ? pos / n : null;
  return { date, n, pos, share, lo: share, hi: share, sale: false, discount: null };
}

/** `days` days ending on `end`, each with `n` reviews; `percent` gives a day's share by how many
 * days before the end it is (0 is the last day). */
export function reviewDays(
  end: string,
  days: number,
  percent: (back: number, date: string) => number,
  n = 100,
): DayPoint[] {
  return Array.from({ length: days }, (_, i) => {
    const back = days - 1 - i;
    const date = addDays(end, -back);
    return reviewDay(date, n, Math.round((n * percent(back, date)) / 100));
  });
}
