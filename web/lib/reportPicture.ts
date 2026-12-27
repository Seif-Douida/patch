// A report's one picture: the share of the days compared and the two weeks before them, worked out
// while the site is built. Positions are percentages of the picture's width.

import { awardsWeekIn, isAwardsDay } from "./awards";
import { median } from "./level";
import { dayName } from "./levelWords";
import { MIN_DAILY_REVIEWS, MIN_POINT_REVIEWS } from "./recent";
import { addDays, type DateRange, fillDays, type SharePoint } from "./series";
import type { DayPoint, Verdict } from "./types";

/** The days before the ones compared: enough to see whether the share was already moving. */
const DAYS_BEFORE = 28;
/** The ordinary days a report compares with (agent/evidence.py): Steam Awards week isn't one. */
const COMPARED = 14;
const SMOOTH_DAYS = 7;
/** The days the "before" number covers on a phone, and how far from its line it reaches. */
const LABEL_DAYS = 9;
const LABEL_NEAR = 0.04;
const LABEL_FAR = 0.2;

export type Band = { left: number; width: number };

export type ReportShare = DateRange & {
  points: SharePoint[]; // one per calendar day
  daily: boolean; // each day's own share, or the share of the seven days up to it
  window: Band; // the days compared
  before: Band; // the days they are compared with
  under: boolean; // the "before" number goes under its line, where the share isn't
  start: Band | null; // the days the change can have started on, when not the window's first
  awards: Band | null;
  description: string;
};

export function reportShare(
  series: readonly DayPoint[],
  window: { start: string; end: string },
  verdict: Verdict | null,
): ReportShare | null {
  const launch = series.find((day) => day.n > 0)?.date;
  if (launch === undefined || launch >= window.start) return null;

  const ordinary: string[] = [];
  for (let day = addDays(window.start, -1); day >= launch; day = addDays(day, -1)) {
    if (!isAwardsDay(day)) ordinary.push(day);
    if (ordinary.length === COMPARED) break;
  }
  const compared = ordinary.at(-1) ?? launch;
  const earliest = addDays(window.start, -DAYS_BEFORE);
  const wanted = compared < earliest ? compared : earliest;
  const from = wanted < launch ? launch : wanted;

  const all = fillDays(series).filter((day) => day.date >= launch && day.date <= window.end);
  const shown = all.filter((day) => day.date >= from);
  const last = shown.at(-1)?.date;
  if (last === undefined || last < window.start) return null;
  const daily = median(shown.map((day) => day.n)) >= MIN_DAILY_REVIEWS;

  const started = verdict?.start_first ?? null;
  // Days on both sides of the change, or in and out of the awards week, are never pooled together.
  const side = (date: string) =>
    `${date >= window.start} ${started !== null && date >= started} ${isAwardsDay(date)}`;
  const points = shown.map(({ date }) => {
    const first = daily ? date : addDays(date, 1 - SMOOTH_DAYS);
    const span = all.filter(
      (day) => day.date >= first && day.date <= date && side(day.date) === side(date),
    );
    const n = span.reduce((sum, day) => sum + day.n, 0);
    const pos = span.reduce((sum, day) => sum + day.pos, 0);
    return { date, share: n >= MIN_POINT_REVIEWS ? pos / n : null };
  });

  const at = (date: string) => shown.findIndex((day) => day.date >= date);
  const band = (first: string, end: string): Band => {
    const [left, right] = [at(first), shown.findLastIndex((day) => day.date <= end) + 1];
    return { left: (100 * left) / shown.length, width: (100 * (right - left)) / shown.length };
  };
  const until = verdict?.start_last ?? started;
  const elsewhere =
    started !== null && until !== null && !(started <= window.start && window.start <= until);
  const week = awardsWeekIn(from, last);

  return {
    from,
    to: last,
    points,
    daily,
    window: band(window.start, last),
    before: band(compared, addDays(window.start, -1)),
    under: goesUnder(points.slice(at(compared), at(compared) + LABEL_DAYS), verdict),
    start: elsewhere ? band(started, until) : null,
    awards: week ? band(week.from, week.to) : null,
    description: describe(from, last, window.start, verdict),
  };
}

/** Whether the "before" number has more room under its line than above it. */
function goesUnder(near: readonly SharePoint[], verdict: Verdict | null): boolean {
  const level = (verdict?.before ?? 0) / 100;
  if (level < LABEL_FAR || level > 1 - LABEL_FAR) return level > 0.5;
  const crossed = (sign: 1 | -1) =>
    near.filter(({ share }) => {
      const away = share === null ? 0 : sign * (share - level);
      return away > LABEL_NEAR && away < LABEL_FAR;
    }).length;
  const [above, under] = [crossed(1), crossed(-1)];
  return above === under ? level >= 0.5 : under < above;
}

function describe(from: string, to: string, start: string, verdict: Verdict | null): string {
  const days = `The share of positive reviews from ${dayName(from)} to ${dayName(to)}.`;
  if (!verdict || verdict.before === null || verdict.after === null) return days;
  return (
    `${days} It was ${verdict.before}% in the two weeks before ${dayName(start)} and ` +
    `${verdict.after}% from that day on.`
  );
}
