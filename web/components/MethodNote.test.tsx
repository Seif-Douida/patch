import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { EVAL_REPORT_URL, MethodNote } from "./MethodNote";

describe("MethodNote", () => {
  afterEach(cleanup);

  it("method_note_shows_the_model_and_its_score", () => {
    render(
      <MethodNote
        model={{ family: "s0", version: "20261012T223218Z", test_macro_f1: 0.6139 }}
      />,
    );

    const note = screen.getByText(/^A small model finds the topics/);
    expect(note.textContent).toContain(
      "A small model finds the topics in each review. It scores 0.61 out of 1 (macro-F1) on " +
        "English and French reviews it never trained on. An AI labelled those reviews, and no " +
        "person has checked the labels.",
    );
    const link = screen.getByRole("link", { name: "How the model was evaluated" });
    expect(link.getAttribute("href")).toBe(EVAL_REPORT_URL);
    expect(EVAL_REPORT_URL).toBe(
      "https://github.com/Seif-Douida/patch/blob/main/reports/aspects/topics-v2-model.md",
    );
  });

  it("without_a_score_it_names_none", () => {
    render(<MethodNote model={{ family: "s0", version: "1", test_macro_f1: null }} />);
    const note = screen.getByText(/^A small model finds the topics/);
    expect(note.textContent).toBe(
      "A small model finds the topics in each review. How the model was evaluated",
    );
  });

  it("no_model_no_note", () => {
    const { container } = render(<MethodNote model={null} />);
    expect(container.textContent).toBe("");
  });
});
