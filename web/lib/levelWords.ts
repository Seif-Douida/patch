// The sentences of the games list and of a game's page. Fixed words chosen by the level's state,
// never written by a model, so a page can't claim more than the numbers do.

import { type Level, type LevelState, MIN_MONTH_REVIEWS } from "./level";
import { joinWords } from "./reports";
import { type DateRange, formatCount } from "./series";

export type NamedLevel = { name: string; level: Level };

const TITLES: Record<LevelState, string> = {
  usual: "At its usual level",
  above: "Above its usual level",
  below: "Below its usual level",
  far_above: "Far above its usual level",
  far_below: "Far below its usual level",
  new: "Too new to tell",
  few: "Too few reviews to tell",
};

const SIDES: Partial<Record<LevelState, string>> = {
  above: "above",
  below: "below",
  far_above: "far above",
  far_below: "far below",
};

const NEEDS_MONTHS = "We need three months of reviews to know what is usual for it.";
const NOTHING_TO_COMPARE = "Its earlier months have too few reviews to compare with.";
/** Above this many games, the list's line counts them instead of naming them. */
const MAX_NAMED = 3;

export function isAway(level: Level): boolean {
  return level.state in SIDES;
}

function isUnknown(level: Level): boolean {
  return level.state === "new" || level.state === "few";
}

export function gameTitle(state: LevelState): string {
  return TITLES[state];
}

function fewReviews(reviews: number): string {
  if (reviews === 0) return "No reviews in the last 30 days.";
  const count = `${formatCount(reviews)} ${reviews === 1 ? "review" : "reviews"}`;
  return `Only ${count} in the last 30 days, and we need ${MIN_MONTH_REVIEWS}.`;
}

/** The line under a game's title. */
export function gameLine(level: Level): string {
  const { now, usual, awards, state } = level;
  if (now === null) return fewReviews(level.reviews);
  const sentences = [`${now}% of the reviews recommend the game over the last 30 days.`];
  if (usual !== null) sentences.push(`In a typical month it is ${usual}%.`);
  else sentences.push(state === "new" ? NEEDS_MONTHS : NOTHING_TO_COMPARE);
  if (awards) {
    const look = awards.share > now ? "better" : "worse";
    sentences.push(
      `Steam Awards week made it look ${look}: ${awards.share}% with that week counted.`,
    );
  }
  return sentences.join(" ");
}

/** The games list's line for a game without a usual level. */
export function unknownLine(level: Level): string {
  if (level.now === null) return fewReviews(level.reviews);
  return `${level.now}% now. ${level.state === "new" ? NEEDS_MONTHS : NOTHING_TO_COMPARE}`;
}

/** How far a game is from its typical month, in points. */
export function awayLine(level: Level): string {
  const points = (level.now ?? 0) - (level.usual ?? 0);
  return `${Math.abs(points)} points ${points > 0 ? "above" : "below"} a typical month`;
}

const NUMBERS = [
  "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
  "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
  "twenty",
];

export function numberWord(n: number): string {
  return NUMBERS[n] ?? String(n);
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** The games list's title. */
export function gamesTitle(games: readonly NamedLevel[]): string {
  const away = games.filter(({ level }) => isAway(level)).length;
  const unknown = games.filter(({ level }) => isUnknown(level)).length;
  if (unknown === games.length) return "No game can be judged yet";
  if (away === 0) {
    return unknown ? "No game is away from its usual level" : "Every game is at its usual level";
  }
  return away === 1
    ? "One game is away from its usual level"
    : `${capital(numberWord(away))} games are away from their usual level`;
}

function awaySentence(away: readonly NamedLevel[]): string {
  if (away.length <= MAX_NAMED) {
    const parts = away.map(
      ({ name, level }, i) => `${name} is ${SIDES[level.state]}${i === 0 ? " it" : ""}`,
    );
    return `${joinWords(parts)}.`;
  }
  const below = away.filter(({ level }) => level.state.endsWith("below")).length;
  const above = away.length - below;
  if (below === 0 || above === 0) {
    return `All ${numberWord(away.length)} are ${below ? "below" : "above"} it.`;
  }
  const verb = (n: number) => (n === 1 ? "is" : "are");
  return capital(
    `${numberWord(below)} ${verb(below)} below it and ${numberWord(above)} ${verb(above)} above.`,
  );
}

/** The line under the games list's title: who is away, then the others. */
export function gamesLine(games: readonly NamedLevel[]): string {
  const away = games.filter(({ level }) => isAway(level));
  const unknown = games.filter(({ level }) => isUnknown(level)).length;
  const usual = games.length - away.length - unknown;
  if (unknown === games.length) return "They are too new, or have too few reviews.";
  if (away.length === 0 && unknown === 0) return "Nothing stands out in the last 30 days.";

  const sentences = away.length ? [awaySentence(away)] : [];
  const where = (n: number) => (n === 1 ? "is where it usually is" : "are where they usually are");
  if (unknown === 0 && usual > 0) {
    sentences.push(`The other ${numberWord(usual)} ${where(usual)}.`);
  } else if (usual > 0) {
    sentences.push(
      `${capital(numberWord(usual))} ${where(usual)}, and ${numberWord(unknown)} can't be judged yet.`,
    );
  } else if (unknown > 0) {
    sentences.push(`${capital(numberWord(unknown))} can't be judged yet.`);
  }
  return sentences.join(" ");
}

const MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December",
];

/** "24 October" */
export function dayName(date: string): string {
  const [, month = 1, day = 1] = date.split("-").map(Number);
  return `${day} ${MONTH_NAMES[month - 1]}`;
}

/** "23 to 30 November", "24 November to 1 December"; with years on request. */
export function dayRange({ from, to }: DateRange, years = false): string {
  const parts = (date: string) => {
    const [year = 0, month = 1, day = 1] = date.split("-").map(Number);
    return { year, month: MONTH_NAMES[month - 1], day };
  };
  const [a, b] = [parts(from), parts(to)];
  const sameYear = a.year === b.year;
  const start = [
    a.day,
    ...(a.month === b.month && sameYear ? [] : [a.month]),
    ...(years && !sameYear ? [a.year] : []),
  ].join(" ");
  return `${start} to ${b.day} ${b.month}${years ? ` ${b.year}` : ""}`;
}

/** The games list's note on Steam Awards week, or null when it lifted no game's number. */
export function awardsNote(games: readonly NamedLevel[]): { lead: string; rest: string } | null {
  const lifted = games.flatMap(({ name, level: { now, awards } }) =>
    now !== null && awards && awards.share > now ? [{ name, now, awards }] : [],
  );
  const most = [...lifted].sort((a, b) => b.awards.share - b.now - (a.awards.share - a.now))[0];
  if (!most) return null;
  return {
    lead:
      `Steam Awards week, ${dayRange(most.awards)}, lifted ${lifted.length} of these ` +
      `${games.length} games.`,
    rest:
      "A review earns part of a Steam badge then, so the numbers below leave that week out. " +
      `With it, ${most.name} would show ${most.awards.share}% instead of ${most.now}%.`,
  };
}
