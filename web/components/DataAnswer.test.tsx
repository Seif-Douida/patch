import { cleanup, render, screen } from "@testing-library/react";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { DataInputs } from "@/lib/answers";

import { DataChip, DataLine } from "./DataAnswer";

const GENERATED = "2026-09-29T03:32:00Z";
const INPUTS: DataInputs = {
  runs: [40, 41].map((run_id) => ({
    run_id,
    started_at: null,
    status: "succeeded",
    duration_s: null,
    stages_s: {},
  })),
  generatedAt: GENERATED,
  dataVersion: 42,
  staleHours: 60,
  open: [],
};

function at(hours: number) {
  vi.setSystemTime(new Date(Date.parse(GENERATED) + hours * 3_600_000));
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("DataAnswer", () => {
  it("the_build_renders_the_build_time_answer", () => {
    at(81);
    expect(renderToString(<DataChip inputs={INPUTS} />)).toContain("Yes");
  });

  it("the_browser_swaps_in_the_stale_answer", () => {
    at(81);
    render(
      <>
        <DataChip inputs={INPUTS} />
        <DataLine inputs={INPUTS} />
      </>,
    );

    expect(screen.getByText("No")).toBeTruthy();
    expect(
      screen.getByText("Nothing new since 29 Sep 2026; nights run every other day."),
    ).toBeTruthy();
  });

  it("a_fresh_page_stays_yes", () => {
    at(10);
    render(<DataChip inputs={INPUTS} />);

    expect(screen.getByText("Yes")).toBeTruthy();
  });
});
