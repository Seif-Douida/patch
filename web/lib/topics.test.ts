import { describe, expect, it } from "vitest";

import { addDays } from "./series";
import { negativeTopics } from "./topics";
import type { AspectSeries } from "./types";

const END = "2026-09-28";
const CODES = ["performance", "content", "developer_trust", "enjoyment", "mods"];

/** Every day has `n` negative reviews; `share` says how many percent mention each topic. */
function aspects(days: number, n: number, share: (back: number, date: string) => number[]) {
  const series: AspectSeries = {
    codes: CODES,
    days: Array.from({ length: days }, (_, i) => {
      const back = days - 1 - i;
      const date = addDays(END, -back);
      const neg = share(back, date).map((s) => Math.round((s * n) / 100));
      return { date, scored: [n, 5], neg, pos: [5, 5, 5, 5, 5], none: [n, 0] };
    }),
  };
  return series;
}

describe("negativeTopics", () => {
  it("gives_the_three_most_mentioned_with_their_typical_month", () => {
    const series = aspects(400, 100, (back) =>
      back < 30 ? [20, 30, 56, 90, 10] : [35, 31, 40, 90, 10],
    );
    const result = negativeTopics(series, END, new Set());
    expect(result?.topics).toEqual([
      { code: "developer_trust", label: "Developer trust", now: 56, usual: 40 },
      { code: "content", label: "Content", now: 30, usual: 31 },
      { code: "performance", label: "Performance", now: 20, usual: 35 },
    ]);
    // Enjoyment is in 90% of them and isn't shown, so developer trust can't be "the most".
    expect(result?.title).toBe(
      "Negative reviews often mention developer trust, more than in a typical month",
    );
  });

  it.each([
    [44, "less than in a typical month"],
    [45, "less than in a typical month"],
    [46, "about as much as in a typical month"],
    [54, "about as much as in a typical month"],
    [55, "more than in a typical month"],
  ])("%i_against_50_reads_%s", (now, words) => {
    const series = aspects(400, 100, (back) => [0, 0, back < 30 ? now : 50, 0, 0]);
    expect(negativeTopics(series, END, new Set())?.title).toContain(words);
  });

  it("leaves_out_the_topics_the_model_finds_poorly", () => {
    const series = aspects(400, 100, () => [20, 30, 56, 90, 40]);
    const codes = negativeTopics(series, END, new Set(["developer_trust"]))?.topics.map(
      (t) => t.code,
    );
    expect(codes).toEqual(["mods", "content", "performance"]);
  });

  it("the_most_only_when_no_hidden_topic_is_mentioned_as_much", () => {
    const title = (share: number[], weak: string[] = []) =>
      negativeTopics(aspects(1, 100, () => share), END, new Set(weak))?.title;
    expect(title([20, 30, 56, 40, 10])).toBe("Negative reviews mention developer trust the most");
    expect(title([20, 30, 56, 56, 10])).toBe("Negative reviews often mention developer trust");
    expect(title([20, 30, 56, 40, 10], ["developer_trust"])).toBe(
      "Negative reviews often mention content",
    );
  });

  it("a_topic_nobody_mentions_isnt_listed", () => {
    const series = aspects(400, 100, () => [0, 30, 0, 90, 0]);
    expect(negativeTopics(series, END, new Set())?.topics.map((t) => t.code)).toEqual(["content"]);
  });

  it("needs_fifty_negative_reviews", () => {
    const few = aspects(1, 49, () => [20, 30, 56, 0, 0]);
    expect(negativeTopics(few, END, new Set())).toEqual({
      n: 49,
      title: "Too few negative reviews to say what they mention",
      topics: [],
    });
    const enough = aspects(1, 50, () => [20, 30, 56, 0, 0]);
    expect(negativeTopics(enough, END, new Set())?.topics).toHaveLength(3);
  });

  it("without_three_earlier_months_there_is_no_typical_one", () => {
    const series = aspects(60, 100, () => [20, 30, 56, 0, 0]);
    const result = negativeTopics(series, END, new Set());
    expect(result?.topics.map((t) => t.usual)).toEqual([null, null, null]);
    expect(result?.title).toBe("Negative reviews mention developer trust the most");
  });

  it("a_steam_awards_week_doesnt_count", () => {
    const series = aspects(400, 100, () => [20, 30, 56, 0, 0]);
    const shifted = {
      ...series,
      days: series.days.map((d) => {
        const date = addDays(d.date, 86); // ends on 23 December
        const awards = date >= "2026-11-23" && date <= "2026-11-30";
        return { ...d, date, neg: awards ? [100, 0, 0, 0, 0] : d.neg };
      }),
    };
    const result = negativeTopics(shifted, "2026-12-23", new Set());
    expect(result?.n).toBe(2300);
    expect(result?.topics[0]).toMatchObject({ code: "developer_trust", now: 56 });
  });

  it("keeps_a_name_in_capitals", () => {
    const series = { ...aspects(1, 100, () => [90, 0, 0, 0, 0]), codes: ["ux_controls", "a", "b", "c", "d"] };
    expect(negativeTopics(series, END, new Set())?.title).toBe(
      "Negative reviews mention UX and controls the most",
    );
  });

  it("a_night_without_a_model_has_no_topics", () => {
    expect(negativeTopics(null, END, new Set())).toBeNull();
    expect(negativeTopics({ codes: CODES, days: [] }, END, new Set())).toBeNull();
  });
});
