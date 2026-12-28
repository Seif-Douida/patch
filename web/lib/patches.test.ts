import { describe, expect, it } from "vitest";

import { clearUpdates, updatesOf, windowTitle } from "./patches";
import type { Patch } from "./types";
import { quietVerdict, sampleVerdict } from "./verdict.fixture";

function patch(date: string, title: string, values: Partial<Patch> = {}): Patch {
  return {
    date,
    title,
    url: `https://example.com/${date}`,
    type: "patch",
    treatment: true,
    effect: null,
    report: null,
    verdict: null,
    ...values,
  };
}

describe("updatesOf", () => {
  it("posts_of_one_update_share_a_row", () => {
    const values = { bundle: "b7", report: "b7", verdict: sampleVerdict() };
    const [update, ...others] = updatesOf([
      patch("2026-10-21", "Devoid of Liberty: 7.2.1", values),
      patch("2026-10-20", "Devoid of Liberty: 7.2.0", values),
    ]);

    expect(others).toEqual([]);
    expect(update).toEqual({
      start: "2026-10-20",
      title: "Devoid of Liberty: 7.2.0 and 7.2.1",
      url: "https://example.com/2026-10-20",
      report: "b7",
      verdict: sampleVerdict(),
    });
  });

  it("updates_are_newest_first_and_other_posts_are_left_out", () => {
    const updates = updatesOf([
      patch("2026-09-01", "Escalation of Freedom", { bundle: "a" }),
      patch("2026-09-15", "Dev blog", { type: "other", treatment: false }),
      patch("2026-10-02", "Patch 7.1.4", { bundle: "b" }),
    ]);
    expect(updates.map((u) => u.title)).toEqual(["Patch 7.1.4", "Escalation of Freedom"]);
  });

  it("older_data_groups_by_the_estimates_first_day", () => {
    const before = (date: string, title: string, start?: string): Patch => {
      const post = patch(date, title, start ? { effect: { start } } : {});
      delete post.verdict;
      delete post.bundle;
      return post;
    };
    const updates = updatesOf([
      before("2026-10-20", "Patch 1", "2026-10-20"),
      before("2026-10-22", "Patch 2", "2026-10-20"),
      before("2026-08-01", "Old patch"),
    ]);
    expect(updates.map((u) => [u.start, u.verdict])).toEqual([
      ["2026-10-20", undefined],
      ["2026-08-01", undefined],
    ]);
  });
});

describe("clearUpdates", () => {
  it("keeps_the_clear_ones_and_those_back_to_usual", () => {
    const verdicts = [
      sampleVerdict(),
      sampleVerdict({ level: "back" }),
      quietVerdict(),
      quietVerdict({ level: "no_data" }),
      null,
    ];
    const updates = updatesOf(
      verdicts.map((verdict, i) => patch(`2026-10-0${i + 1}`, `Patch ${i}`, { verdict })),
    );
    expect(clearUpdates(updates).map((u) => u.title)).toEqual(["Patch 1", "Patch 0"]);
  });
});

describe("windowTitle", () => {
  it("titles_join_like_a_sentence", () => {
    expect(windowTitle(["Hotfix 7.1.4"])).toBe("Hotfix 7.1.4");
    expect(
      windowTitle([
        "Devoid of Liberty: 7.2.0",
        "Devoid of Liberty: 7.2.1",
        "Devoid of Liberty: 7.2.2",
      ]),
    ).toBe("Devoid of Liberty: 7.2.0, 7.2.1 and 7.2.2");
    expect(windowTitle(["Escalation of Freedom", "Hotfix 7.1.4"])).toBe(
      "Escalation of Freedom and 1 more",
    );
    expect(windowTitle(["Hotfix", "Hotfix"])).toBe("Hotfix and 1 more");
  });

  it("an_update_is_named_after_itself_not_after_its_announcement", () => {
    expect(windowTitle(["Path of Exile 2 Fully Releases Soon - What You Need to Know"])).toBe(
      "Path of Exile 2 Full Release",
    );
    expect(
      windowTitle([
        "Path of Exile 2 Launches in Early Access Soon - What You Need to Know",
        "0.1.0d Patch Notes",
      ]),
    ).toBe("Path of Exile 2 Early Access Launch and 1 more");
  });
});
