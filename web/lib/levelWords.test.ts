import { describe, expect, it } from "vitest";

import type { Level, LevelState } from "./level";
import {
  awardsNote,
  awayLine,
  gameLine,
  gameTitle,
  gamesLine,
  gamesTitle,
  type NamedLevel,
  unknownLine,
} from "./levelWords";

const WEEK = { from: "2026-11-23", to: "2026-11-30" };

function level(state: LevelState, now: number | null = 70, usual: number | null = 70): Level {
  return { state, now, usual, reviews: 2000, awards: null };
}

function games(...states: LevelState[]): NamedLevel[] {
  return states.map((state, i) => ({ name: `Game ${"ABCDEFGHIJ"[i]}`, level: level(state) }));
}

describe("a game's title and line", () => {
  it.each<[LevelState, string]>([
    ["usual", "At its usual level"],
    ["above", "Above its usual level"],
    ["below", "Below its usual level"],
    ["far_above", "Far above its usual level"],
    ["far_below", "Far below its usual level"],
    ["new", "Too new to tell"],
    ["few", "Too few reviews to tell"],
  ])("%s_reads_%s", (state, title) => {
    expect(gameTitle(state)).toBe(title);
  });

  it("gives_now_and_usual", () => {
    expect(gameLine(level("far_below", 45, 77))).toBe(
      "45% of the reviews recommend the game over the last 30 days. In a typical month it is 77%.",
    );
  });

  it("names_the_awards_week_that_moved_it", () => {
    const lifted = { ...level("far_below", 45, 77), awards: { ...WEEK, share: 59 } };
    expect(gameLine(lifted)).toMatch(
      / Steam Awards week made it look better: 59% with that week counted\.$/,
    );
    const lowered = { ...level("usual", 45, 47), awards: { ...WEEK, share: 44 } };
    expect(gameLine(lowered)).toMatch(/ made it look worse: 44% with that week counted\.$/);
  });

  it("says_why_a_game_cant_be_judged", () => {
    expect(gameLine(level("new", 87, null))).toBe(
      "87% of the reviews recommend the game over the last 30 days. " +
        "We need three months of reviews to know what is usual for it.",
    );
    expect(gameLine({ ...level("few", null, null), reviews: 40 })).toBe(
      "Only 40 reviews in the last 30 days, and we need 100.",
    );
    expect(gameLine({ ...level("few", null, null), reviews: 1 })).toMatch(/^Only 1 review in/);
    expect(gameLine({ ...level("few", null, null), reviews: 0 })).toBe(
      "No reviews in the last 30 days.",
    );
    expect(gameLine(level("few", 80, null))).toBe(
      "80% of the reviews recommend the game over the last 30 days. " +
        "Its earlier months have too few reviews to compare with.",
    );
    expect(unknownLine(level("new", 87, null))).toBe(
      "87% now. We need three months of reviews to know what is usual for it.",
    );
    expect(unknownLine({ ...level("few", null, null), reviews: 40 })).toBe(
      "Only 40 reviews in the last 30 days, and we need 100.",
    );
  });

  it("says_how_far_a_game_is", () => {
    expect(awayLine(level("far_below", 45, 77))).toBe("32 points below a typical month");
    expect(awayLine(level("above", 72, 65))).toBe("7 points above a typical month");
  });
});

describe("the games list's title and line", () => {
  const cases: [string, NamedLevel[], string, string][] = [
    [
      "two away",
      games("far_below", "above", "usual", "usual", "usual"),
      "Two games are away from their usual level",
      "Game A is far below it and Game B is above. The other three are where they usually are.",
    ],
    [
      "one away",
      games("below", "usual"),
      "One game is away from its usual level",
      "Game A is below it. The other one is where it usually is.",
    ],
    [
      "three away and one unknown",
      games("far_below", "below", "far_above", "usual", "usual", "new"),
      "Three games are away from their usual level",
      "Game A is far below it, Game B is below and Game C is far above. " +
        "Two are where they usually are, and one can't be judged yet.",
    ],
    [
      "many away",
      games("far_below", "below", "far_above", "above", "above"),
      "Five games are away from their usual level",
      "Two are below it and three are above.",
    ],
    [
      "many away on one side",
      games("far_below", "below", "below", "below", "few", "new"),
      "Four games are away from their usual level",
      "All four are below it. Two can't be judged yet.",
    ],
    [
      "none away",
      games("usual", "usual"),
      "Every game is at its usual level",
      "Nothing stands out in the last 30 days.",
    ],
    [
      "none away and one unknown",
      games("usual", "usual", "few"),
      "No game is away from its usual level",
      "Two are where they usually are, and one can't be judged yet.",
    ],
    [
      "nothing to judge",
      games("new", "few"),
      "No game can be judged yet",
      "They are too new, or have too few reviews.",
    ],
  ];

  it.each(cases)("%s", (_, list, title, line) => {
    expect(gamesTitle(list)).toBe(title);
    expect(gamesLine(list)).toBe(line);
  });
});

describe("awardsNote", () => {
  const lifted = (name: string, now: number, share: number): NamedLevel => ({
    name,
    level: { ...level("usual", now), awards: { ...WEEK, share } },
  });

  it("counts_the_lifted_games_and_shows_the_one_it_moved_most", () => {
    const list = [lifted("Game A", 49, 61), lifted("Game B", 45, 59), ...games("usual")];
    expect(awardsNote(list)).toEqual({
      lead: "Steam Awards week, 23 to 30 November, lifted 2 of these 3 games.",
      rest:
        "A review earns part of a Steam badge then, so the numbers below leave that week out. " +
        "With it, Game B would show 59% instead of 45%.",
    });
  });

  it("spells_a_week_that_runs_into_december", () => {
    const awards = { from: "2025-11-24", to: "2025-12-01", share: 80 };
    const list = [{ name: "Game Z", level: { ...level("usual", 70), awards } }, ...games("usual")];
    expect(awardsNote(list)?.lead).toBe(
      "Steam Awards week, 24 November to 1 December, lifted 1 of these 2 games.",
    );
  });

  it("is_absent_when_no_game_was_lifted", () => {
    expect(awardsNote(games("usual", "below"))).toBeNull();
    expect(awardsNote([lifted("Game A", 50, 48)])).toBeNull();
  });
});

it("no_sentence_names_a_cause", () => {
  const list = games("far_below", "above", "usual", "new", "few");
  const text = [
    gamesTitle(list),
    gamesLine(list),
    ...list.flatMap((g) => [gameTitle(g.level.state), gameLine(g.level)]),
  ].join(" ");
  expect(text).not.toMatch(/caus|because|update|patch/i);
});
