import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { reviewDays } from "@/lib/level.fixture";
import { reportShare } from "@/lib/reportPicture";
import type { Verdict } from "@/lib/types";
import { sampleVerdict } from "@/lib/verdict.fixture";

import { ReportPicture } from "./ReportPicture";

const SERIES = reviewDays("2026-08-30", 200, (_, date) => (date >= "2026-07-03" ? 65 : 85));

function draw(verdict: Verdict | null) {
  const share = reportShare(SERIES, { start: "2026-07-02", end: "2026-07-15" }, verdict);
  if (!share) throw new Error("nothing to draw");
  return render(<ReportPicture share={share} verdict={verdict} />).container;
}

describe("ReportPicture", () => {
  afterEach(cleanup);

  it("names_the_update_the_start_and_both_numbers", () => {
    const picture = draw(sampleVerdict());
    expect([...picture.querySelectorAll(".picture-mark")].map((m) => m.textContent)).toEqual([
      "2 July",
      "It started here",
    ]);
    expect(picture.querySelector(".picture-number")?.textContent).toBe("85% before");
    expect(picture.querySelector(".picture-now")?.textContent).toBe("65% after");
    expect(picture.querySelectorAll(".picture-average")).toHaveLength(2);
    expect(screen.getByRole("img").getAttribute("aria-label")).toMatch(/^The share of positive/);
  });

  it("two_marks_never_run_into_each_other", () => {
    // The earlier one ends at its line, the later one starts there.
    const late = [...draw(sampleVerdict()).querySelectorAll<HTMLElement>(".picture-mark")];
    expect(late.map((m) => (m.style.right ? "ends" : "starts"))).toEqual(["ends", "starts"]);
    cleanup();
    const early = sampleVerdict({ start_first: "2026-06-28", start_last: "2026-06-28" });
    const marks = [...draw(early).querySelectorAll<HTMLElement>(".picture-mark")];
    expect(marks.map((m) => (m.style.right ? "ends" : "starts"))).toEqual(["starts", "ends"]);
  });

  it("an_older_report_gets_the_days_without_the_averages", () => {
    const picture = draw(null);
    expect(picture.querySelector(".picture-window")).not.toBeNull();
    expect(picture.querySelector(".picture-average")).toBeNull();
    expect(picture.querySelector(".picture-number")).toBeNull();
  });
});
