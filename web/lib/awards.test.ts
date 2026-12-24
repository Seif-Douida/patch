import { describe, expect, it } from "vitest";

import { AWARDS_WEEKS, awardsWeekIn, isAwardsDay } from "./awards";

describe("isAwardsDay", () => {
  it("holds_the_week_s_first_and_last_day_only", () => {
    expect(isAwardsDay("2026-11-22")).toBe(false);
    expect(isAwardsDay("2026-11-23")).toBe(true);
    expect(isAwardsDay("2026-11-30")).toBe(true);
    expect(isAwardsDay("2026-12-01")).toBe(false);
  });
});

describe("awardsWeekIn", () => {
  it("finds_a_week_that_touches_the_range", () => {
    expect(awardsWeekIn("2026-11-30", "2026-12-23")).toEqual({
      from: "2026-11-23",
      to: "2026-11-30",
    });
    expect(awardsWeekIn("2026-12-01", "2026-12-23")).toBeNull();
    expect(awardsWeekIn("2026-10-01", "2026-11-22")).toBeNull();
  });

  it("gives_the_latest_week_of_a_long_range", () => {
    expect(awardsWeekIn("2024-10-01", "2026-12-23")?.from).toBe("2026-11-23");
  });
});

it("the_weeks_are_in_order_and_last_eight_days", () => {
  for (const week of AWARDS_WEEKS) {
    expect((Date.parse(week.to) - Date.parse(week.from)) / 86_400_000).toBe(7);
  }
  expect([...AWARDS_WEEKS].map((w) => w.from)).toEqual([...AWARDS_WEEKS].map((w) => w.from).sort());
});
