import { describe, expect, it } from "vitest";

import {
  MIN_WEEK_SCORED,
  weakAspects,
  NO_REASON,
  aspectLabel,
  weeklyAspectShares,
  withNoReason,
} from "./aspects";
import { CODES } from "./aspects.fixture";
import type { AspectDay, AspectSeries } from "./types";

function counts(values: Partial<Record<string, number>>): number[] {
  return CODES.map((code) => values[code] ?? 0);
}

function day(date: string, scored: [number, number], neg = {}, pos = {}): AspectDay {
  return { date, scored, neg: counts(neg), pos: counts(pos) };
}

function series(days: AspectDay[]): AspectSeries {
  return { codes: CODES, days };
}

describe("weeklyAspectShares", () => {
  it("weekly_shares_sum_counts_not_shares", () => {
    // Monday 5 Oct 2026: 2 of 10 negative reviews mention performance; Tuesday: 20 of 20.
    // Averaging the two days' shares would give 60%; the week's share is 22 of 30.
    const weeks = weeklyAspectShares(
      series([
        day("2026-10-05", [10, 0], { performance: 2 }),
        day("2026-10-06", [20, 0], { performance: 20 }),
      ]),
      "neg",
      { from: "2026-10-05", to: "2026-10-11" },
    );

    expect(weeks).toHaveLength(1);
    const [week] = weeks;
    expect(week?.start).toBe("2026-10-05");
    expect(week?.n).toBe(30);
    expect(week?.counts[0]).toBe(22);
    expect(week?.shares[0]).toBeCloseTo(22 / 30);
    expect(week?.shares[1]).toBe(0);
  });

  it("thin_weeks_are_null", () => {
    // Weeks run Monday to Sunday over the whole range, so the columns stay on the calendar:
    // a week with nothing scored, or fewer than MIN_WEEK_SCORED of that polarity, has no share.
    const weeks = weeklyAspectShares(
      series([
        day("2026-09-30", [MIN_WEEK_SCORED - 1, 40], { content: 3 }, { content: 10 }),
        day("2026-10-14", [MIN_WEEK_SCORED, 0], { content: 5 }),
      ]),
      "neg",
      { from: "2026-09-28", to: "2026-10-18" },
    );

    expect(weeks.map((w) => w.start)).toEqual(["2026-09-28", "2026-10-05", "2026-10-12"]);
    expect(weeks.map((w) => w.n)).toEqual([MIN_WEEK_SCORED - 1, 0, MIN_WEEK_SCORED]);
    expect(weeks[0]?.shares.every((share) => share === null)).toBe(true);
    expect(weeks[1]?.shares.every((share) => share === null)).toBe(true);
    expect(weeks[2]?.shares[CODES.indexOf("content")]).toBeCloseTo(0.5);
    // The same week has enough positive reviews.
    const positive = weeklyAspectShares(
      series([day("2026-09-30", [MIN_WEEK_SCORED - 1, 40], {}, { content: 10 })]),
      "pos",
      { from: "2026-09-28", to: "2026-10-04" },
    );
    expect(positive[0]?.shares[CODES.indexOf("content")]).toBeCloseTo(0.25);
  });

  it("days_outside_the_range_are_left_out", () => {
    const weeks = weeklyAspectShares(
      series([
        day("2026-10-04", [50, 0], { performance: 50 }),
        day("2026-10-07", [20, 0], { performance: 5 }),
      ]),
      "neg",
      { from: "2026-10-07", to: "2026-10-09" },
    );

    expect(weeks.map((w) => [w.start, w.n])).toEqual([["2026-10-05", 20]]);
    expect(weeks[0]?.shares[0]).toBeCloseTo(0.25);
  });
});

describe("withNoReason", () => {
  it("the_reviews_that_give_no_reason_are_one_more_row", () => {
    const days = [
      { ...day("2026-10-05", [20, 10], { mods: 5 }), none: [4, 3] as [number, number] },
      day("2026-10-06", [5, 0]), // a day without the count adds none
    ];
    const range = { from: "2026-10-05", to: "2026-10-11" };

    const extended = withNoReason(series(days));

    expect(extended.codes).toEqual([...CODES, NO_REASON]);
    expect(aspectLabel(NO_REASON)).toBe("Gives no reason");
    expect(weeklyAspectShares(extended, "neg", range)[0]?.shares.at(-1)).toBeCloseTo(4 / 25);
    expect(weeklyAspectShares(extended, "pos", range)[0]?.shares.at(-1)).toBeCloseTo(3 / 10);
  });

  it("older_data_has_no_such_row", () => {
    const before = series([day("2026-10-05", [20, 10])]);
    expect(withNoReason(before)).toBe(before);
  });

  it("every_aspect_has_a_label", () => {
    for (const code of CODES) expect(aspectLabel(code)).not.toBe(code);
  });
});

describe("weakAspects", () => {
  it("names_aspects_under_the_f1_bar", () => {
    const model = {
      family: "s0",
      version: "v1",
      test_macro_f1: 0.61,
      aspect_f1: { performance: 0.87, ux_controls: 0.48, access_drm: 0.18 },
    };
    expect([...weakAspects(model)].sort()).toEqual(["access_drm", "ux_controls"]);
    expect(weakAspects({ ...model, aspect_f1: undefined }).size).toBe(0);
    expect(weakAspects(null).size).toBe(0);
  });
});
