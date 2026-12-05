import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { QUESTIONS } from "@/lib/answers";
import { ISSUES_URL } from "@/lib/monitoring";
import type { OpenAlert } from "@/lib/types";

import { CheckSummary, QuestionSection, StatusChip, type SummaryRow } from "./CheckSummary";

afterEach(cleanup);

const ROWS: SummaryRow[] = (["data", "reviews", "model", "reports"] as const).map((id) => ({
  href: `#${id}`,
  question: QUESTIONS[id],
  chip: <StatusChip answer="yes" />,
  line: `The ${id} line.`,
}));

const ALERTS: OpenAlert[] = [
  {
    number: 101,
    title: "drift: language mix",
    label: "drift",
    opened_at: "2026-09-22T03:41:00Z",
  },
  { number: 104, title: "data stale", label: "alert", opened_at: "2026-09-28T12:17:00Z" },
];

describe("StatusChip", () => {
  it("each_chip_has_its_word_and_shape", () => {
    const cases = [
      ["yes", "Yes"],
      ["no", "No"],
      ["unknown", "Can't tell yet"],
    ] as const;
    for (const [answer, word] of cases) {
      const { container } = render(<StatusChip answer={answer} />);
      const chip = container.querySelector(".chip");
      expect(chip?.textContent).toBe(word);
      expect(chip?.classList.contains(`chip-${answer}`)).toBe(true);
      expect(chip?.querySelector("svg")?.getAttribute("aria-hidden")).toBe("true");
      cleanup();
    }
  });
});

describe("CheckSummary", () => {
  it("the_summary_lists_five_rows", () => {
    render(<CheckSummary rows={ROWS} alerts={[]} />);

    const list = screen.getByRole("list", { name: "Where each check stands" });
    expect(list.querySelectorAll(":scope > li")).toHaveLength(5);
    for (const row of ROWS) {
      const link = screen.getByRole("link", { name: `Details: ${row.question}` });
      expect(link.getAttribute("href")).toBe(row.href);
    }
  });

  it("no_open_issue_says_none", () => {
    render(<CheckSummary rows={ROWS} alerts={[]} />);

    expect(screen.getByText("None")).toBeTruthy();
    expect(screen.getByText("No issue is open.")).toBeTruthy();
    expect(screen.getByRole("link", { name: "What opens one" }).getAttribute("href")).toBe(
      "#rules",
    );
    expect(screen.getByRole("link", { name: "All issues" }).getAttribute("href")).toBe(
      ISSUES_URL,
    );
  });

  it("open_issues_are_listed_with_their_dates", () => {
    render(<CheckSummary rows={ROWS} alerts={ALERTS} />);

    expect(screen.getByText("2 open")).toBeTruthy();
    const issues = screen.getByRole("list", { name: "Open alerts" });
    const link = within(issues).getByRole("link", { name: "#101 drift: language mix" });
    expect(link.getAttribute("href")).toBe(`${ISSUES_URL}/101`);
    expect(link.parentElement?.textContent).toBe("#101 drift: language mix, opened 22 Sep 2026");
    expect(screen.queryByText("No issue is open.")).toBeNull();
  });
});

describe("QuestionSection", () => {
  it("a_section_heading_is_the_question_alone", () => {
    render(
      <QuestionSection id="data" question={QUESTIONS.data} chip={<StatusChip answer="no" />}>
        <p>Body</p>
      </QuestionSection>,
    );

    const heading = screen.getByRole("heading", { level: 2 });
    expect(heading.textContent).toBe(QUESTIONS.data);
    expect(screen.getByRole("region", { name: QUESTIONS.data }).id).toBe("data");
    expect(heading.contains(screen.getByText("No"))).toBe(false);
  });
});
