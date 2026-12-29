import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { GameEvent } from "@/lib/events";
import { updatesOf } from "@/lib/patches";
import type { Patch } from "@/lib/types";
import { quietVerdict, sampleVerdict } from "@/lib/verdict.fixture";

import { EventList } from "./EventList";

const CLEAR: GameEvent = {
  number: 1,
  kind: "update",
  name: "Devoid of Liberty: 7.2.0 and 7.2.1",
  line: "20 October 2026. Fell from 86% to 16%.",
  chip: "Clear change",
  level: "clear",
  report: "b7",
  href: "https://example.com/7.2.0",
  at: 41,
  lane: 0,
  laneNarrow: 0,
};
const AWARDS: GameEvent = {
  ...CLEAR,
  number: 2,
  kind: "awards",
  name: "Steam Awards week",
  line: "23 to 30 November 2026. 75% that week.",
  chip: "Not about the game",
  level: "awards",
  report: null,
  href: null,
};
const LATEST: GameEvent = {
  ...CLEAR,
  number: 3,
  name: "Wings of Annihilation",
  line: "20 December 2026.",
  chip: "Too soon to tell",
  level: "waiting",
  report: null,
  href: "https://example.com/8.0.0",
};

function post(date: string, extra: Partial<Patch> = {}): Patch {
  return {
    date,
    title: `Patch of ${date}`,
    url: `https://example.com/${date}`,
    type: "patch",
    treatment: true,
    effect: null,
    bundle: date,
    report: null,
    verdict: quietVerdict(),
    ...extra,
  };
}

function draw(numbered: GameEvent[], patches: Patch[], others = updatesOf(patches)) {
  return render(
    <EventList appid={553850} numbered={numbered} others={others} patches={patches} />,
  ).container;
}

const chipsShown = (root: ParentNode) =>
  [...root.querySelectorAll(".update-level")].map((chip) => chip.textContent);

describe("EventList", () => {
  afterEach(cleanup);

  it("each_row_carries_its_number_and_leads_to_the_proof", () => {
    draw([CLEAR, AWARDS, LATEST], [post("2026-10-20"), post("2026-12-20")]);
    const list = screen.getByRole("list", { name: "What happened" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows.map((row) => row.querySelector(".event-number")?.textContent)).toEqual([
      "1",
      "2",
      "3",
    ]);
    expect(rows[0]?.textContent).toBe(
      "1Devoid of Liberty: 7.2.0 and 7.2.120 October 2026. Fell from 86% to 16%.Clear change",
    );
    // Its report, or the studio's post until there is one; Steam Awards week has neither.
    expect(rows.map((row) => row.querySelector("a")?.getAttribute("href") ?? null)).toEqual([
      expect.stringMatching(/^\/games\/553850\/reports\/b7\/?$/),
      null,
      "https://example.com/8.0.0",
    ]);
    expect(chipsShown(list)).toEqual(["Clear change", "Not about the game", "Too soon to tell"]);
  });

  it("a_clear_change_comes_with_its_limit", () => {
    const limit = /isn't always the update's doing/;
    draw([CLEAR], [post("2026-10-20")]);
    expect(screen.getByText(limit)).toBeTruthy();
    cleanup();
    draw([AWARDS, LATEST], [post("2026-12-20")]);
    expect(screen.queryByText(limit)).toBeNull();
  });

  it("the_other_updates_are_counted_and_one_click_away", () => {
    const patches = [
      post("2026-09-22"),
      post("2026-10-20", { verdict: sampleVerdict(), report: "b7" }),
    ];
    draw([CLEAR], patches, updatesOf(patches).slice(1));
    expect(
      screen.getByText(/^Another update, on 22 September, had no clear change after it\./),
    ).toBeTruthy();
    expect(screen.queryByRole("button", { name: "All updates (2)" })).toBeNull();

    const details = screen.getByText("See all 2 updates").closest("details");
    if (!details) throw new Error("no details element");
    details.open = true;
    fireEvent(details, new Event("toggle"));
    const all = screen.getByRole("button", { name: "All updates (2)" });
    expect(all.getAttribute("aria-pressed")).toBe("true");
    expect(chipsShown(details)).toEqual(["Clear change", "No clear change"]);
  });

  it("without_numbers_only_the_list_is_left", () => {
    const blog = post("2026-09-01", { type: "other", treatment: false });
    draw([], [blog]);
    expect(screen.queryByRole("list", { name: "What happened" })).toBeNull();
    expect(screen.getByText("See every post")).toBeTruthy();
    cleanup();
    draw([], [blog, post("2026-03-01")], []);
    expect(screen.getByText("See the update and every post")).toBeTruthy();
    cleanup();
    expect(draw([], []).textContent).toBe("");
  });
});
