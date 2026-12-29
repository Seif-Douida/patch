// The numbers of the "How we know" page. scripts/hidden_drops.py writes them beside its report
// (reports/evals/hidden-drops.md); run it again when the verdict's rules change.

import numbers from "./hiddenDrops.json";
import type { VerdictLevel } from "./types";
import { LEVEL_NAMES } from "./verdict";

const percent = (part: number, whole: number) => Math.round((100 * part) / whole);

const { ordinary_days: ordinary, drops, updates } = numbers;

export type HiddenDrop = { name: string; hidden: boolean; share: number };

/** How often a report calls a clear change: with nothing hidden first, then by the drop's size. */
export const HIDDEN_DROPS: readonly HiddenDrop[] = [
  { name: "No drop", hidden: false, share: percent(ordinary.clear, ordinary.checked) },
  ...drops.map((drop) => ({
    name: `${drop.points} points`,
    hidden: true,
    share: percent(drop.clear, drop.checked),
  })),
];

/** The picture's title: "Reports see 76% of the 10-point drops". */
export function dropsTitle(points = 10): string {
  const drop = drops.find((d) => d.points === points);
  if (!drop) throw new Error(`no drop of ${points} points was measured`);
  return `Reports see ${percent(drop.clear, drop.checked)}% of the ${points}-point drops`;
}

/** One ordinary day in this many is followed by a clear change. */
export const ONE_ORDINARY_DAY_IN = Math.round(ordinary.checked / ordinary.clear);

/** A game's share of the 10-point drops, where we see the most and the least of them. */
const seenIn = (game: (typeof numbers.games)[number] | undefined) => {
  if (!game) throw new Error("no game was measured by itself");
  return { name: game.name, share: percent(game.clear, game.checked), points: game.points };
};
export const BEST_SEEN = seenIn(numbers.games.at(0));
export const WORST_SEEN = seenIn(numbers.games.at(-1));

export const UPDATES_CHECKED = updates.checked;
export const DATES_CHECKED = numbers.dates;

const MEANINGS: readonly [VerdictLevel, string][] = [
  ["clear", "5 points or more, and more than the game moves by itself."],
  ["back", "The same, ending at the game's usual level."],
  ["none", "Nothing beyond the game's own swings."],
  ["no_data", "Too few reviews or past weeks."],
];

export type AnswerMeaning = { level: VerdictLevel; name: string; meaning: string; updates: number };

export const ANSWERS: readonly AnswerMeaning[] = MEANINGS.map(([level, meaning]) => ({
  level,
  name: LEVEL_NAMES[level],
  meaning,
  updates: updates[level],
}));
