// The numbered events of a game's picture: which ones get a number, where it stands, and the
// sentence of its row. Worked out while the site is built, from fixed rules and words.

import { awardsWeekIn } from "./awards";
import { capital, dayName, dayRange, numberWord } from "./levelWords";
import type { Update } from "./patches";
import { MIN_POINT_REVIEWS, type RecentShare } from "./recent";
import { joinWords } from "./reports";
import { addDays, type DateRange } from "./series";
import type { DayPoint, Verdict, VerdictLevel } from "./types";
import { CLEAR_POINTS, fullDay, isClear, rowWords } from "./verdict";

export const MAX_EVENTS = 5;
/** Two numbers closer than this, in percent of the picture's width, would touch: on a screen of
 * 40rem (a plot of about 490 px), and on the narrowest phone (about 180 px). */
const TOUCH_WIDE = 6;
const TOUCH_NARROW = 16;
/** A change that starts this many days after an update, or more, says so. */
const LATE_DAYS = 3;
/** A report compares at least this many days from the update on. */
const LEAST_DAYS = 7;
/** The mark of a report whose days include Steam Awards week (agent/verdict.py). */
const AWARDS_MARK = "awards_week";
/** The rest line names this many updates by their day; above it, it only counts them. */
const MAX_NAMED = 3;

export type GameEvent = {
  number: number;
  kind: "update" | "awards";
  name: string;
  line: string; // when, and what the reviews did
  chip: string | null; // null in site data from before the verdicts
  level: VerdictLevel | "waiting" | "awards";
  report: string | null;
  href: string | null; // the studio's post
  at: number; // in percent of the picture's width
  lane: number; // how many numbers it stands above, so that none touch
  laneNarrow: number; // the same on a phone
};

const moved = ({ verdict }: Update) => (verdict?.after ?? 0) - (verdict?.before ?? 0);
const points = (update: Update) => Math.abs(moved(update));
const hasClearChange = ({ verdict }: Update) => verdict != null && isClear(verdict.level);

/** For each position, left to right, the lowest lane where it touches no other. */
export function lanes(positions: readonly number[], touch: number): number[] {
  const last: number[] = []; // the last position in each lane
  return positions.map((at) => {
    const free = last.findIndex((other) => at - other >= touch);
    const lane = free === -1 ? last.length : free;
    last[lane] = at;
    return lane;
  });
}

function daysAfter(from: string, to: string): number {
  return Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);
}

/** When a clear change started, if it wasn't with the update; `start` is the days it can be. */
export function startWords(update: string, start: DateRange): string {
  if (start.to < update) return ", starting before the update came out";
  const [first, last] = [daysAfter(update, start.from), daysAfter(update, start.to)];
  if (first < LATE_DAYS) return "";
  return `, starting ${first === last ? first : `${first} to ${last}`} days after the update`;
}

/** Whether the days compared after an update include days of Steam Awards week. */
function inAwardsWeek(update: string, report: Verdict | null): boolean {
  if (report?.marks.includes(AWARDS_MARK)) return true;
  return awardsWeekIn(update, addDays(update, LEAST_DAYS - 1)) !== null;
}

/** What a reader should know before crediting the update; `report` is its report's verdict. */
function caution(update: Update, report: Verdict | null): string {
  if (points(update) < CLEAR_POINTS) return "";
  // A move of this size only fails to be a clear change when the game moves as much by itself.
  if (update.verdict?.level === "none") return ", but this game can move that much by itself";
  const { start_first: from, start_last: to } = report ?? {};
  const start = from && to ? startWords(update.start, { from, to }) : "";
  // The week lifts most games, so it only casts doubt on a rise.
  const lifted = moved(update) > 0 && inAwardsWeek(update.start, report);
  return `${start}${lifted ? ", but Steam Awards week was in those days" : ""}`;
}

function updateLine(update: Update, report: Verdict | null): string {
  const change = rowWords(update.verdict)?.change;
  return `${fullDay(update.start)}.${change ? ` ${change}${caution(update, report)}.` : ""}`;
}

/** The share over some days, in whole percent; null with hardly any reviews. */
function shareOver(series: readonly DayPoint[], { from, to }: DateRange): number | null {
  const days = series.filter((day) => day.date >= from && day.date <= to);
  const n = days.reduce((sum, day) => sum + day.n, 0);
  const pos = days.reduce((sum, day) => sum + day.pos, 0);
  return n >= MIN_POINT_REVIEWS ? Math.round((100 * pos) / n) : null;
}

function awardsLine(series: readonly DayPoint[], week: DateRange, today: string): string {
  const next = { from: addDays(week.to, 1), to: addDays(week.to, 7) };
  const during = shareOver(series, week);
  const after = next.to <= today ? shareOver(series, next) : null;
  const shares =
    during === null
      ? ""
      : today < week.to
        ? ` ${during}% so far.`
        : ` ${during}% that week${after === null ? "" : `, ${after}% the week after`}.`;
  return (
    `${dayRange(week, true)}.${shares} ` +
    "Reviews earn a Steam badge then, so most games rise."
  );
}

/**
 * The picture's events, numbered from left to right: Steam Awards week, the latest update and the
 * largest clear changes, five at most; then the other updates in view, oldest first. `updates` come
 * newest first, and `verdictOf` reads the verdict in an update's report.
 */
export function gameEvents(
  recent: RecentShare,
  series: readonly DayPoint[],
  updates: readonly Update[],
  verdictOf: (report: string) => Verdict | null,
): { numbered: GameEvent[]; others: Update[] } {
  const inView = updates.filter(({ start }) => start >= recent.from && start <= recent.to);
  const week = awardsWeekIn(recent.from, recent.to);
  const latest = inView.slice(0, 1);
  const room = MAX_EVENTS - latest.length - (week ? 1 : 0);
  const clear = inView
    .slice(1)
    .filter(hasClearChange)
    .sort((a, b) => points(b) - points(a))
    .slice(0, room);
  const kept = new Set([...latest, ...clear]);

  const placed: Omit<GameEvent, "number" | "lane" | "laneNarrow">[] = [...kept].map((update) => ({
    kind: "update",
    name: update.title,
    line: updateLine(update, update.report === null ? null : verdictOf(update.report)),
    chip: rowWords(update.verdict)?.level ?? null,
    level: update.verdict?.level ?? "waiting",
    report: update.report,
    href: update.url,
    at: (100 * daysAfter(recent.from, update.start)) / recent.points.length,
  }));
  if (week && recent.awards) {
    placed.push({
      kind: "awards",
      name: "Steam Awards week",
      line: awardsLine(series, week, recent.to),
      chip: "Not about the game",
      level: "awards",
      report: null,
      href: null,
      at: recent.awards.left + recent.awards.width / 2,
    });
  }
  placed.sort((a, b) => a.at - b.at);
  const positions = placed.map(({ at }) => at);
  const wide = lanes(positions, TOUCH_WIDE);
  const narrow = lanes(positions, TOUCH_NARROW);

  return {
    numbered: placed.map((event, i) => ({
      ...event,
      number: i + 1,
      lane: wide[i] ?? 0,
      laneNarrow: narrow[i] ?? 0,
    })),
    others: inView.filter((update) => !kept.has(update)).reverse(),
  };
}

/** What became of the updates in view without a number; null when there's nothing to say. */
export function restLine(others: readonly Update[]): string | null {
  const clear = others.filter(hasClearChange).length;
  const quiet = others.filter(({ verdict }) => verdict?.level === "none");
  const sentences: string[] = [];
  if (clear > 0) {
    sentences.push(
      `${capital(numberWord(clear))} smaller clear ${clear === 1 ? "change is" : "changes are"} ` +
        "in the full list.",
    );
  }
  if (quiet.length > 0) {
    const days = quiet.map(({ start }) => start).sort();
    const named = days.length <= MAX_NAMED ? `, on ${joinWords(days.map(dayName))},` : "";
    sentences.push(
      days.length === 1
        ? `Another update${named} had no clear change after it.`
        : `${capital(numberWord(days.length))} other updates${named} had no clear change after them.`,
    );
  }
  return sentences.length > 0 ? sentences.join(" ") : null;
}
