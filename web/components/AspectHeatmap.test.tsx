import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { CODES } from "@/lib/aspects.fixture";
import type { AspectDay, AspectSeries } from "@/lib/types";

import { AspectHeatmap } from "./AspectHeatmap";

function counts(values: Partial<Record<string, number>>): number[] {
  return CODES.map((code) => values[code] ?? 0);
}

function day(date: string, scored: [number, number], neg = {}, pos = {}): AspectDay {
  return { date, scored, neg: counts(neg), pos: counts(pos) };
}

// Three weeks: two with enough reviews, one thin.
const ASPECTS: AspectSeries = {
  codes: CODES,
  days: [
    day("2026-09-28", [40, 20], { performance: 10, content: 2 }, { content: 10 }),
    day("2026-10-05", [3, 30], { performance: 3 }, { performance: 3, story_characters: 15 }),
    day("2026-10-12", [20, 20], { stability_bugs: 7 }, { content: 1 }),
  ],
};

function renderHeatmap() {
  return render(<AspectHeatmap aspects={ASPECTS} from="2026-09-28" to="2026-10-18" />);
}

// Each cell's colour class, keyed by the share it shows: the same share must keep its colour.
function coloursByShare(): Map<string, string> {
  const map = new Map<string, string>();
  for (const cell of document.querySelectorAll<HTMLElement>("[data-share]")) {
    map.set(cell.dataset.share ?? "", cell.dataset.level ?? "");
  }
  return map;
}

describe("AspectHeatmap", () => {
  afterEach(cleanup);

  it("heatmap_has_a_row_per_aspect_and_no_table", () => {
    const { container } = renderHeatmap();

    const grid = screen.getByRole("grid", { name: /negative reviews/i });
    expect(within(grid).getAllByRole("row")).toHaveLength(CODES.length);
    expect(within(grid).getAllByRole("rowheader").map((h) => h.textContent)[0]).toBe(
      "Performance",
    );
    expect(within(grid).getAllByRole("gridcell")).toHaveLength(3 * CODES.length);
    // The thin week, every row.
    expect(grid.querySelectorAll("[data-thin]")).toHaveLength(CODES.length);
    // The weekly table is gone (design F6): the grid's cells carry the same numbers by name.
    expect(screen.queryByRole("table")).toBeNull();
    expect(container.querySelector("details.table-view")).toBeNull();
  });

  it("toggle_switches_the_ramp_and_keeps_the_levels", () => {
    renderHeatmap();
    const negative = screen.getByRole("button", { name: "Negative reviews" });
    const positive = screen.getByRole("button", { name: "Positive reviews" });
    expect(negative.getAttribute("aria-pressed")).toBe("true");
    // Negative reviews are drawn in the red ramp, positive ones in the blue (design F5).
    expect(screen.getByRole("grid").getAttribute("data-polarity")).toBe("neg");
    expect(screen.getByLabelText("Colour key").getAttribute("data-polarity")).toBe("neg");
    const before = coloursByShare();
    const performance = document.querySelector<HTMLElement>(
      '[data-aspect-row="performance"] [data-week="2026-09-28"]',
    );
    expect(performance?.dataset.share).toBe("0.25");

    fireEvent.click(positive);

    expect(positive.getAttribute("aria-pressed")).toBe("true");
    expect(negative.getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("grid", { name: /positive reviews/i })).toBeTruthy();
    const after = document.querySelector<HTMLElement>(
      '[data-aspect-row="performance"] [data-week="2026-09-28"]',
    );
    expect(after?.dataset.share).toBe("0");
    expect(screen.getByRole("grid").getAttribute("data-polarity")).toBe("pos");
    expect(screen.getByLabelText("Colour key").getAttribute("data-polarity")).toBe("pos");
    // The scale is fixed: a share keeps its level across the toggle; only the hue changes.
    for (const [share, level] of coloursByShare()) {
      if (before.has(share)) expect(level).toBe(before.get(share));
    }
  });

  it("hover_readout_leads_with_the_value", () => {
    renderHeatmap();
    const cell = document.querySelector<HTMLElement>(
      '[data-aspect-row="performance"] [data-week="2026-09-28"]',
    ) as HTMLElement;
    const thin = document.querySelector<HTMLElement>(
      '[data-aspect-row="performance"] [data-week="2026-10-05"]',
    ) as HTMLElement;
    const readout = screen.getByTestId("heatmap-readout");

    fireEvent.pointerEnter(cell);

    expect(readout.querySelector("strong")?.textContent).toBe("25%");
    expect(readout.textContent).toContain("of 40 negative reviews mention performance");
    expect(readout.textContent).toContain("Week of 28 Sep 2026");

    // Keyboard focus shows the same; a thin week says why it has no share.
    fireEvent.focus(thin);
    expect(readout.querySelector("strong")?.textContent).toBe("3");
    expect(readout.textContent).toContain("negative reviews read, too few for a share");
  });
});

describe("AspectHeatmap, more", () => {
  afterEach(cleanup);

  it("reviews_that_give_no_reason_are_the_last_row", () => {
    const days = ASPECTS.days.map((d) => ({ ...d, none: [8, 5] as [number, number] }));
    render(<AspectHeatmap aspects={{ codes: CODES, days }} from="2026-09-28" to="2026-10-18" />);

    const headers = screen.getAllByRole("rowheader").map((h) => h.textContent);
    expect(headers).toHaveLength(CODES.length + 1);
    expect(headers.at(-1)).toBe("Gives no reason");
    expect(screen.getByText(/The last row is the share that mentions no topic/)).toBeTruthy();
    fireEvent.pointerEnter(
      document.querySelector('[data-aspect-row="no_reason"] [data-week="2026-09-28"]') as Element,
    );
    expect(screen.getByTestId("heatmap-readout").textContent).toContain(
      "20% of 40 negative reviews give no reason",
    );
  });

  it("keyboard_entry_survives_a_shorter_range", () => {
    const { rerender } = renderHeatmap();
    const last = document.querySelector<HTMLElement>(
      '[data-aspect-row="performance"] [data-week="2026-10-12"]',
    ) as HTMLElement;
    fireEvent.focus(last);

    rerender(<AspectHeatmap aspects={ASPECTS} from="2026-09-28" to="2026-10-04" />);

    const entries = document.querySelectorAll('[role="gridcell"][tabindex="0"]');
    expect(entries).toHaveLength(1);
  });

  it("weak_aspects_are_marked", () => {
    render(
      <AspectHeatmap
        aspects={ASPECTS}
        from="2026-09-28"
        to="2026-10-18"
        weak={["ux_controls"]}
      />,
    );

    const headers = screen.getAllByRole("rowheader");
    const ux = headers.find((h) => h.textContent?.startsWith("UX and controls"));
    expect(ux?.textContent).toContain("UX and controls*");
    expect(headers[0]?.textContent).toBe("Performance");
    const note = /^\* Found less reliably: the model scores under 0.5 out of 1 \(F1\) on this topic/;
    expect(screen.getByText(note)).toBeTruthy();
    // One child holds the name and its mark, so a name that wraps on a phone keeps the mark
    // beside its last word (narrow screens lay the label out as a flex row).
    expect(ux?.children).toHaveLength(1);
    expect(ux?.children[0]?.textContent).toBe("UX and controls* (found less reliably)");
  });
});
