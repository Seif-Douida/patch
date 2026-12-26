import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Hypothesis, PublicReport, ReportClaim, Verdict } from "@/lib/types";

import { ReportView } from "./ReportView";

function hypothesis(code: Hypothesis["code"], status: Hypothesis["status"]): Hypothesis {
  return { code, status, rule: `${code}.test`, evidence: {} };
}

function claim(id: string, text: string, extra: Partial<ReportClaim> = {}): ReportClaim {
  return {
    claim_id: id,
    text,
    claim_type: "comparative",
    value: null,
    unit: null,
    reworded: false,
    supported_by: 0,
    ...extra,
  };
}

function verdict(extra: Partial<Verdict> = {}): Verdict {
  return {
    version: "v1",
    level: "likely",
    title: "Likely the update",
    lede: "Positive reviews fell from 85% to 65% in the 14 days from the update of 2 July 2026.",
    before: 85,
    after: 65,
    reasons: ["That is more than this game moves by itself."],
    held_back: ["A Steam sale was running. That rarely moves the share."],
    also: ["At least half of the change comes from another mix of players."],
    doubts: ["sale"],
    named: ["sale", "who_reviewed"],
    events: [],
    ...extra,
  };
}

// Invented: a sale over the patch's days, the patch's own effect not established.
function report(extra: Partial<PublicReport> = {}): PublicReport {
  return {
    report_id: "5011-14d",
    appid: 900002,
    scope: "bundle",
    bundle_id: "5011",
    horizon: 14,
    question: null,
    window: { start: "2026-07-02", end: "2026-07-15" },
    data_version: 42,
    model_ids: { gather: "model-a", draft: "model-a", summary: "model-b" },
    prompt_version: "5a3c9e1f0b72",
    summary: "Reviews stayed about as positive after the patch; a sale ran over the same days.",
    confidence: "medium",
    basic: false,
    // Not in order: the page puts them in order.
    hypotheses: [
      hypothesis("H3", "rejected"),
      hypothesis("H1", "inconclusive"),
      hypothesis("H5", "inconclusive"),
      hypothesis("H2", "supported"),
      hypothesis("H4", "rejected"),
    ],
    findings: [
      { title: "The patch", hypothesis: "H1", claim_ids: ["c2"] },
      { title: "The sale", hypothesis: "H2", claim_ids: ["c1"] },
    ],
    claims: [
      claim("c1", "Reviews per day doubled during the sale, from 45 to 92.", {
        based_on: 1288,
        supported_by: null,
      }),
      claim("c2", "The data are consistent with the patch moving the share by about -0.6 points.", {
        claim_type: "causal",
        reworded: true,
        supported_by: null, // an estimate: no review count behind it
      }),
    ],
    withheld: {},
    rule_pass_rates: { V1: 1, V2: 1 },
    ...extra,
  };
}

function precedes(first: Element, second: Element): boolean {
  return Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING);
}

describe("ReportView", () => {
  afterEach(cleanup);

  it("the_verdict_comes_first_with_its_reasons", () => {
    render(<ReportView report={report()} verdict={verdict()} />);

    const block = screen.getByRole("region", { name: "Likely the update" });
    expect(within(block).getByRole("heading", { level: 2 }).textContent).toBe("Likely the update");
    expect(within(block).getByText(/^Positive reviews fell from 85% to 65%/)).toBeTruthy();
    const lists = within(block).getAllByRole("list");
    expect(lists.map((l) => l.previousElementSibling?.textContent)).toEqual([
      "Why likely, and not established?",
      "What holds it back",
      "What else was going on",
    ]);
    expect(lists.map((l) => l.textContent)).toEqual([
      "That is more than this game moves by itself.",
      "A Steam sale was running. That rarely moves the share.",
      "At least half of the change comes from another mix of players.",
    ]);
    // It replaces the report's own summary, and nothing on the page says anything surer.
    expect(screen.queryByText(/^Reviews stayed about as positive/)).toBeNull();
    expect(precedes(block, screen.getByText(/doubled during the sale/))).toBe(true);
    expect(document.body.textContent).not.toMatch(/Supported|Inconclusive|Ruled out|confidence/i);
  });

  it.each([
    ["established", "Why established?", "What we can't rule out"],
    ["clear", "Why a clear change?", "Why not the update?"],
    ["none", "Why no clear change?", "What holds it back"],
    ["no_data", "Why can't we tell?", "What holds it back"],
  ] as const)("a_%s_verdict_asks_its_own_questions", (level, why, held) => {
    render(<ReportView report={report()} verdict={verdict({ level, title: "Title" })} />);

    const titles = screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent);
    expect(titles.slice(0, 2)).toEqual([why, held]);
  });

  it("a_verdict_with_nothing_to_hold_back_shows_no_empty_list", () => {
    render(<ReportView report={report()} verdict={verdict({ held_back: [], also: [] })} />);

    const block = screen.getByRole("region", { name: "Likely the update" });
    expect(within(block).getAllByRole("list")).toHaveLength(1);
  });

  it("an_answers_own_verdict_shows_and_a_newer_one_replaces_it", () => {
    // Ask's answers carry theirs; a patch report's page gets tonight's from the site data.
    const own = verdict({ level: "clear", title: "A clear change, cause unknown" });
    const { rerender } = render(<ReportView report={report({ verdict: own })} />);
    expect(screen.getByRole("region", { name: "A clear change, cause unknown" })).toBeTruthy();

    rerender(<ReportView report={report({ verdict: own })} verdict={verdict()} />);
    expect(screen.getByRole("region", { name: "Likely the update" })).toBeTruthy();
    expect(screen.queryByText("A clear change, cause unknown")).toBeNull();
  });

  it("a_report_from_before_the_verdicts_keeps_its_summary", () => {
    render(<ReportView report={report()} verdict={null} />);

    const summary = screen.getByText(/^Reviews stayed about as positive/);
    expect(precedes(summary, screen.getByText(/doubled during the sale/))).toBe(true);
    expect(screen.queryByRole("heading", { name: /^Why/ })).toBeNull();
  });

  it("a_figure_says_how_many_reviews_it_came_from", () => {
    render(<ReportView report={report()} />);

    const sale = screen.getByRole("region", { name: "A price change or sale" });
    expect(within(sale).getByText("from 1,288 reviews")).toBeTruthy();
    expect(screen.queryByText(/supported by/)).toBeNull();
    // An estimate has no review count: no line rather than a wrong one.
    const patch = screen.getByRole("region", { name: "The update" });
    expect(patch.querySelector(".claim-support")).toBeNull();
  });

  it("a_claim_resting_on_reviews_says_how_many_support_it", () => {
    const quoted = claim("c3", "A player reports crashes on load.", { supported_by: 1 });
    const figure = claim("c4", "A day's positive share.", { based_on: 1, supported_by: null });
    const findings = [{ title: "The patch", hypothesis: "H1" as const, claim_ids: ["c3", "c4"] }];
    render(<ReportView report={report({ claims: [quoted, figure], findings })} />);

    expect(screen.getByText("supported by 1 review")).toBeTruthy();
    expect(screen.getByText("from 1 review")).toBeTruthy();
  });

  it("claims_sit_under_their_explanation", () => {
    render(<ReportView report={report()} />);

    const patch = screen.getByRole("region", { name: "The update" });
    const sale = screen.getByRole("region", { name: "A price change or sale" });
    expect(within(patch).getByText(/consistent with the patch/)).toBeTruthy();
    expect(within(patch).queryByText(/doubled during the sale/)).toBeNull();
    expect(within(sale).getByText(/doubled during the sale/)).toBeTruthy();
    expect(within(sale).getByText("from 1,288 reviews")).toBeTruthy();
    // The patch comes before the sale, in hypothesis order; explanations without a claim get no
    // section of their own.
    expect(precedes(patch, sale)).toBe(true);
    expect(screen.queryByRole("region", { name: /Off-topic reviews/ })).toBeNull();
    // A claim the findings don't file still shows, at the end.
    cleanup();
    render(
      <ReportView
        report={report({
          claims: [...report().claims, claim("c3", "The game sold 40% more copies.")],
        })}
      />,
    );
    const other = screen.getByRole("region", { name: "Also found" });
    expect(within(other).getByText("The game sold 40% more copies.")).toBeTruthy();
  });

  it("withheld_shows_kinds_and_counts_only", () => {
    render(<ReportView report={report({ withheld: { V2: 2, V4: 1, V7: 1 } })} />);

    const withheld = screen.getByText("Withheld by the verifier (4)").closest("details");
    expect(withheld).not.toBeNull();
    const lines = within(withheld as HTMLElement)
      .getAllByRole("listitem")
      .map((item) => item.textContent);
    expect(lines).toEqual([
      "2 claims with a number that didn't match the data",
      "1 claim of cause that the estimate didn't support",
      "1 claim that repeated a review's own words",
    ]);
    // Folded at the bottom: after every claim.
    expect(precedes(screen.getByText(/doubled during the sale/), withheld as Element)).toBe(true);

    cleanup();
    render(<ReportView report={report()} />);
    expect(screen.queryByText(/Withheld by the verifier/)).toBeNull();
  });

  it("reworded_claims_say_so", () => {
    render(<ReportView report={report()} />);

    const reworded = screen.getByText(/consistent with the patch/).closest("li");
    const plain = screen.getByText(/doubled during the sale/).closest("li");
    expect(within(reworded as HTMLElement).getByText(/^Reworded by the verifier/)).toBeTruthy();
    expect(within(plain as HTMLElement).queryByText(/Reworded/)).toBeNull();
  });

  it("a_window_cut_at_the_data_says_so", () => {
    // Ask, a few days after a patch: the week asked about runs past the last day of data.
    const cut = report({
      scope: "question",
      horizon: 7,
      window: { start: "2026-10-29", end: "2026-11-03" },
      data_ends: "2026-11-03",
    });
    render(<ReportView report={cut} />);

    const meta = screen.getByText(/^From 29 Oct to 3 Nov 2026\./);
    expect(meta.textContent).toMatch(/The data runs only to 3 Nov 2026, so this covers 6 days\./);
    expect(screen.queryByText(/The 7 days from/)).toBeNull();

    cleanup();
    render(<ReportView report={report()} />);
    expect(screen.getByText(/^The 14 days from 2 Jul to 15 Jul 2026\./)).toBeTruthy();
    expect(screen.queryByText(/The data runs only to/)).toBeNull();
  });

  it("basic_report_says_so", () => {
    render(<ReportView report={report({ basic: true, model_ids: {} })} />);

    const notice = screen.getByRole("note");
    expect(notice.textContent).toMatch(/^Written without the language model/);
    expect(precedes(notice, screen.getByText(/doubled during the sale/))).toBe(true);
    expect(screen.getByText(/without a language model, from data version 42/)).toBeTruthy();

    cleanup();
    render(<ReportView report={report()} />);
    expect(screen.queryByRole("note")).toBeNull();
    expect(screen.getByText(/by model-a and model-b, from data version 42/)).toBeTruthy();
    expect(screen.getByText(/prompt version 5a3c9e1f0b72/)).toBeTruthy();
  });
});
