import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Patch } from "@/lib/types";
import { quietVerdict, sampleVerdict } from "@/lib/verdict.fixture";

import { PatchList } from "./PatchList";

function post(date: string, title: string, extra: Partial<Patch> = {}): Patch {
  return {
    date,
    title,
    url: `https://example.com/${date}/${title.replace(/\W+/g, "-")}`,
    type: "patch",
    treatment: true,
    bundle: title,
    report: null,
    verdict: null,
    ...extra,
  };
}

const blog = (date: string, title: string) =>
  post(date, title, { type: "other", treatment: false, bundle: null });

function august(count: number, extra: Partial<Patch> = {}): Patch[] {
  return Array.from({ length: count }, (_, i) =>
    post(`2026-08-${String(i + 1).padStart(2, "0")}`, `Patch 0.${i + 1}`, extra),
  );
}

const renderList = (patches: Patch[]) => render(<PatchList appid={553850} patches={patches} />);
const rows = () => [...document.querySelectorAll<HTMLElement>(".update-row")];
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

describe("PatchList", () => {
  afterEach(cleanup);

  it("opens_on_every_update_with_the_clear_changes_a_click_away", () => {
    renderList([
      post("2026-09-10", "Update 2", { report: "b7", verdict: sampleVerdict() }),
      post("2026-08-10", "Patch 1.1", { report: "b6", verdict: quietVerdict() }),
    ]);

    expect(rows().map((r) => r.querySelector(".update-level")?.textContent)).toEqual([
      "Clear change",
      "No clear change",
    ]);
    expect(screen.queryByText(/isn't always the update's doing/)).toBeNull();

    press("Clear changes (1)");
    const [row, ...others] = rows();
    expect(others).toEqual([]);
    expect(row?.textContent).toBe(
      "Update 210 September 2026. Fell from 85% to 65%.Clear change",
    );
    // Next adds the trailing slash in the build (trailingSlash: true), not under Vitest.
    expect(row?.getAttribute("href")).toMatch(/^\/games\/553850\/reports\/b7\/?$/);
    expect(screen.getByText(/isn't always the update's doing/)).toBeTruthy();
  });

  it("without_a_clear_change_there_is_no_view_for_them", () => {
    renderList([post("2026-09-10", "Patch 1.2"), ...august(1, { verdict: quietVerdict() })]);

    expect(screen.queryByRole("button", { name: /^Clear changes/ })).toBeNull();
    expect(rows().map((r) => r.querySelector(".update-level")?.textContent)).toEqual([
      "Too soon to tell",
      "No clear change",
    ]);
    // Without a report yet, the row leads to the studio's post.
    expect(rows()[0]?.getAttribute("href")).toBe("https://example.com/2026-09-10/Patch-1-2");
  });

  it("a_studio_that_posts_elsewhere_has_a_note", () => {
    const note = /posts most of its small updates on its own forum/;
    render(<PatchList appid={2694490} patches={august(1)} />);
    expect(screen.getByText(note)).toBeTruthy();

    cleanup();
    renderList(august(1));
    expect(screen.queryByText(note)).toBeNull();
  });

  it("shows_eight_rows_then_ten_more", () => {
    renderList(august(20));

    expect(rows()).toHaveLength(8);
    expect(screen.getByText("12 older updates")).toBeTruthy();
    press("Show 10 more");
    expect(rows()).toHaveLength(18);
    press("Show 2 more");
    expect(rows()).toHaveLength(20);
    expect(screen.queryByRole("button", { name: /^Show \d+ more$/ })).toBeNull();

    cleanup();
    renderList(august(9));
    expect(screen.getByText("1 older update")).toBeTruthy();
  });

  it("every_post_is_listed_newest_first_and_starts_again_at_eight", () => {
    const others = Array.from({ length: 5 }, (_, i) => blog(`2026-09-0${i + 1}`, `Dev blog ${i + 1}`));
    renderList([...august(20), ...others]);
    press("Show 10 more");

    press("Every post (25)");
    const pressed = screen.getByRole("button", { name: "Every post (25)" });
    expect(pressed.getAttribute("aria-pressed")).toBe("true");
    const body = within(screen.getByRole("table")).getAllByRole("row").slice(1);
    expect(body).toHaveLength(8);
    const first = within(body[0] as HTMLElement).getByRole("link");
    expect(first.textContent).toBe("Dev blog 5");
    expect(first.getAttribute("rel")).toBe("noopener noreferrer");
    expect(body[5]?.textContent).toContain("Patch");
    expect(screen.getByText("17 older posts")).toBeTruthy();

    press("All updates (20)");
    expect(rows()).toHaveLength(8);
  });

  it("show_more_moves_focus_to_the_first_new_row", () => {
    renderList([...august(12), blog("2026-09-01", "Dev blog")]);

    press("Show 4 more");
    // The button is gone (nothing left); focus lands on the first row it revealed, not the page.
    expect(document.activeElement).toBe(rows()[8]);

    press("Every post (13)");
    press("Show 5 more");
    const links = within(screen.getByRole("table")).getAllByRole("link");
    expect(document.activeElement).toBe(links[8]);
  });

  it("without_an_update_it_opens_on_the_posts", () => {
    renderList([blog("2026-09-01", "Dev blog")]);
    expect(within(screen.getByRole("table")).getByText("Dev blog")).toBeTruthy();
    press("All updates (0)");
    expect(screen.getByText("No updates in this period.")).toBeTruthy();
  });
});
