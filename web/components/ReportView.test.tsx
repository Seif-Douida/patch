import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { PublicReport, ReportClaim, Said } from "@/lib/types";
import { quietVerdict, sampleVerdict } from "@/lib/verdict.fixture";

import { ReportView } from "./ReportView";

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

// Invented.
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
    summary: "Reviews stayed about as positive after the patch.",
    confidence: "medium",
    basic: false,
    hypotheses: [],
    findings: [
      { title: "More crashes", hypothesis: "H1", claim_ids: ["c2"] },
      { title: "The sale", hypothesis: "H2", claim_ids: ["c1"] },
    ],
    claims: [
      claim("c1", "Reviews per day doubled during the sale, from 45 to 92.", {
        based_on: 1288,
        supported_by: null,
      }),
      claim("c2", "Several players report crashes on load.", { supported_by: 3 }),
    ],
    withheld: {},
    rule_pass_rates: { V1: 1, V2: 1 },
    ...extra,
  };
}

// Invented.
function players(extra: Partial<Said> = {}): Said {
  return {
    version: "1a2b3c",
    points: [
      { text: "The game crashes when a mission starts.", share: 35, before: 4 },
      { text: "Logging in now needs a second account.", share: 12, before: null },
    ],
    counted: 500,
    total: 4772,
    counted_before: 151,
    total_before: 151,
    grew: true,
    withheld: [],
    ...extra,
  };
}

const POST = { url: "https://example.com/news/5011" };

function detailsOf(summary: string): HTMLElement {
  const details = screen.getByText(summary).closest("details");
  if (!details) throw new Error(`no details for ${summary}`);
  return details;
}

describe("ReportView", () => {
  afterEach(cleanup);

  it("the_title_says_what_changed_and_the_line_since_when", () => {
    render(<ReportView report={report()} verdict={sampleVerdict()} heading="h1" />);

    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Positive reviews fell from 85% to 65%",
    );
    expect(screen.getByText(/^It started on 3 July 2026/)).toBeTruthy();
    expect(screen.getByText("2 Jul to 15 Jul 2026")).toBeTruthy();
    expect(screen.queryByText(/^Reviews stayed about as positive/)).toBeNull();
  });

  it("a_clear_change_lists_what_came_out_with_its_posts", () => {
    render(<ReportView report={report()} verdict={sampleVerdict()} patches={[POST]} />);

    const around = screen.getByRole("region", { name: "What came out around then" });
    const items = within(around).getAllByRole("listitem");
    expect(items.map((li) => li.textContent)).toEqual([
      "2 JulyUpdatePatch 0.9.4",
      "3 JulySteam sale, 40% off",
    ]);
    const link = within(around).getByRole("link", { name: "Patch 0.9.4" });
    expect(link.getAttribute("href")).toBe("https://example.com/news/5011");
    expect(within(around).getByText(/doesn't make something its cause/)).toBeTruthy();
  });

  it("an_update_known_by_its_announcement_has_its_own_name", () => {
    const soon = "Path of Exile 2 Fully Releases Soon - What You Need to Know";
    const [update] = sampleVerdict().around;
    if (!update) throw new Error("the sample has no update");
    const around = [
      { ...update, title: soon },
      { ...update, kind: "content" as const, day: "2026-07-04", title: "The Big One Launches Soon" },
    ];
    render(<ReportView report={report()} verdict={sampleVerdict({ around })} patches={[POST]} />);

    expect(screen.getByRole("link", { name: "Path of Exile 2 Full Release" })).toBeTruthy();
    expect(screen.getByText("The Big One Launches Soon")).toBeTruthy(); // not an update: as posted
  });

  it("an_undated_change_doesnt_say_around_then", () => {
    const undated = sampleVerdict({ start_first: null, start_last: null, around_more: 2 });
    render(<ReportView report={report()} verdict={undated} />);

    const around = screen.getByRole("region", { name: "What came out in these days" });
    expect(within(around).getByText("And 2 more.")).toBeTruthy();
    expect(within(around).queryByRole("link")).toBeNull(); // a post the page doesn't know of
  });

  it("what_players_say_comes_first_with_a_count_behind_each_sentence", () => {
    render(<ReportView report={report()} verdict={sampleVerdict()} said={players()} />);

    const section = screen.getByRole("region", { name: "What players say" });
    const rows = within(section).getAllByRole("listitem");
    expect(rows.map((row) => row.textContent)).toEqual([
      "The game crashes when a mission starts. 35 from 4",
      "Logging in now needs a second account. 12",
    ]);
    expect(within(section).getByText(/^In every 100 negative reviews\./)).toBeTruthy();
    expect(section.textContent).toContain(
      "Counted by an AI on 500 of the 4,772 negative reviews long enough to read, picked at random.",
    );
    expect(section.textContent).toMatch(
      /^What players sayIt's what players say, not a cause we found\./,
    );
    const titles = screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent);
    expect(titles[1]).toBe("What players say"); // right after the report's own title
    expect(detailsOf("How we measured this").textContent).toContain("at least 10 in every 100");
  });

  it.each([
    [{ counted: 151, total: 151 }, "on all 151 negative reviews long enough to read."],
    [{ counted: 149, total: 151 }, "on 149 of the 151 negative reviews long enough to read."],
  ])("a_small_period_is_counted_whole_%#", (counts, words) => {
    render(<ReportView report={report()} verdict={sampleVerdict()} said={players(counts)} />);

    expect(screen.getByRole("region", { name: "What players say" }).textContent).toContain(words);
  });

  it("when_no_complaint_grew_the_section_says_so", () => {
    const { rerender } = render(
      <ReportView report={report()} verdict={sampleVerdict()} said={players({ grew: false })} />,
    );
    expect(screen.getByText(/none of them clearly grew\.$/)).toBeTruthy();

    rerender(<ReportView report={report()} verdict={sampleVerdict()} said={players()} />);
    expect(screen.queryByText(/none of them clearly grew\.$/)).toBeNull();
  });

  it("without_a_section_or_a_clear_change_nothing_is_said", () => {
    const { rerender } = render(<ReportView report={report()} verdict={sampleVerdict()} />);
    expect(screen.queryByText("What players say")).toBeNull();
    expect(detailsOf("How we measured this").textContent).not.toContain("in every 100 negative");

    rerender(<ReportView report={report()} verdict={quietVerdict()} said={players()} />);
    expect(screen.queryByText("What players say")).toBeNull();
  });

  it("the_complaints_stand_against_the_weeks_before", () => {
    render(<ReportView report={report()} verdict={sampleVerdict()} />);
    const grew = screen.getByRole("region", { name: "Complaints that grew" });
    expect(within(grew).getByRole("listitem").textContent).toBe("Stability and bugs 18 from 2");

    cleanup();
    const rose = sampleVerdict({
      before: 65,
      after: 85,
      complaints: [{ aspect: "stability_bugs", before: 17.5, after: 1.5 }],
    });
    render(<ReportView report={report()} verdict={rose} />);
    expect(screen.getByRole("region", { name: "Complaints that shrank" })).toBeTruthy();

    cleanup();
    const none = sampleVerdict({ complaints: [], complaints_note: "No single complaint grew." });
    render(<ReportView report={report()} verdict={none} />);
    const plain = screen.getByRole("region", { name: "What players complain about" });
    expect(within(plain).getByText("No single complaint grew.")).toBeTruthy();
  });

  it("it_says_how_sure_we_are_and_what_else_we_saw", () => {
    render(<ReportView report={report()} verdict={sampleVerdict()} />);
    const sure = screen.getByRole("region", { name: "How sure are we?" });
    expect([...sure.querySelectorAll("p")].map((p) => p.textContent)).toEqual([
      "This game rarely moves that much by itself in weeks without an update.",
      "We don't name a cause.",
    ]);
    const also = screen.getByRole("region", { name: "What else we saw" });
    expect(within(also).getByText(/^31% of negative reviews mention an update/)).toBeTruthy();

    cleanup();
    render(<ReportView report={report()} verdict={sampleVerdict({ also: [] })} />);
    expect(screen.queryByRole("region", { name: "What else we saw" })).toBeNull();
  });

  it("an_update_is_named_with_its_post_whatever_the_verdict", () => {
    const update = { title: "Patch 0.9.4", url: "https://example.com/news/5011" };
    render(<ReportView report={report()} verdict={quietVerdict()} update={update} />);
    const link = screen.getByRole("link", { name: "Patch 0.9.4" });
    expect(link.getAttribute("href")).toBe("https://example.com/news/5011");
    expect(link.parentElement?.textContent).toBe("The update: Patch 0.9.4");

    cleanup();
    render(<ReportView report={report()} verdict={quietVerdict()} />); // a question about no update
    expect(screen.queryByText(/^The update/)).toBeNull();
  });

  it("no_clear_change_is_short", () => {
    render(<ReportView report={report()} verdict={quietVerdict()} />);

    expect(screen.getByRole("heading", { name: "No clear change" })).toBeTruthy();
    expect(screen.getByText(/The share moved by 1 point/)).toBeTruthy();
    expect(screen.queryByRole("region", { name: /came out/ })).toBeNull();
    expect(screen.queryByRole("region", { name: /complain/i })).toBeNull();
    expect(screen.queryByRole("region", { name: "How sure are we?" })).toBeNull();
  });

  it("an_answers_own_verdict_shows_and_a_newer_one_replaces_it", () => {
    const own = report({ verdict: quietVerdict() });
    render(<ReportView report={own} />);
    expect(screen.getByRole("heading", { level: 2, name: "No clear change" })).toBeTruthy();

    cleanup();
    render(<ReportView report={own} verdict={sampleVerdict()} />);
    expect(screen.queryByText("No clear change")).toBeNull();
  });

  it("a_report_from_before_the_verdicts_keeps_its_summary", () => {
    render(<ReportView report={report()} heading="h1" fallbackTitle="After Patch 0.9.4" />);

    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("After Patch 0.9.4");
    expect(screen.getByText(/^Reviews stayed about as positive/)).toBeTruthy();
    expect(screen.queryByRole("region", { name: /came out/ })).toBeNull();
  });

  it("the_models_own_headings_never_show", () => {
    // No rule can check a heading against the data, and one said "Patch 2.51 impact".
    render(<ReportView report={report()} />);
    expect(screen.queryByText("More crashes")).toBeNull();
    expect(screen.queryByText("The sale")).toBeNull();
  });

  it("a_sentence_resting_on_a_few_reviews_is_left_out_and_counted", () => {
    const one = claim("c3", "Some players miss the old menu.", { supported_by: 1 });
    const { container } = render(
      <ReportView report={report({ claims: [...report().claims, one], withheld: { V4: 1 } })} />,
    );
    const text = container.textContent ?? "";
    expect(text).not.toContain("Several players");
    expect(text).not.toContain("Some players");
    expect(text).not.toContain("supported by");
    const held = screen.getByText("We held back:").parentElement;
    const lines = [...(held?.querySelectorAll("li") ?? [])].map((li) => li.textContent);
    expect(lines).toEqual([
      "1 claim that named a cause",
      "2 claims that rested on a few reviews, not on a count",
    ]);
  });

  it("a_report_with_only_such_sentences_announces_none", () => {
    const [, several] = report().claims;
    render(<ReportView report={report({ claims: several ? [several] : [] })} />);
    const text = detailsOf("What the numbers say").textContent;
    expect(text).toContain("The AI wrote no sentence we can show for these days.");
    expect(text).toContain("1 claim that rested on a few reviews, not on a count");
    expect(text).not.toContain("An AI wrote these sentences");
    expect(text).not.toContain("Written by");
  });

  it("claims_wait_behind_a_click_with_what_they_rest_on", () => {
    const day = claim("c4", "A day's share.", { based_on: 1, supported_by: null });
    render(<ReportView report={report({ claims: [...report().claims, day] })} />);

    const details = detailsOf("What the numbers say");
    expect(details.hasAttribute("open")).toBe(false);
    const text = details.textContent ?? "";
    expect(text).toContain("from 45 to 92. from 1,288 reviews");
    expect(text).toContain("A day's share. from 1 review");
    expect(text).toContain("Written by model-a and model-b, from data version 42");
  });

  it("the_method_links_the_tests_behind_it", () => {
    render(<ReportView report={report()} />);

    const details = detailsOf("How we measured this");
    const link = within(details).getByRole("link", { name: "How we test our reports", hidden: true });
    expect(link.getAttribute("href")).toMatch(/^\/how-we-know\/?$/);
  });

  it("withheld_shows_kinds_and_counts_only", () => {
    const [numbers] = report().claims;
    const claims = numbers ? [numbers] : [];
    render(<ReportView report={report({ claims, withheld: { V2: 2, V4: 1, V7: 1 } })} />);
    const withheld = screen.getByText("We held back:").parentElement;
    const lines = [...(withheld?.querySelectorAll("li") ?? [])].map((li) => li.textContent);
    expect(lines).toEqual([
      "2 claims with a number that didn't match the data",
      "1 claim that named a cause",
      "1 claim that repeated a review's own words",
    ]);

    cleanup();
    render(<ReportView report={report({ claims })} />);
    expect(screen.queryByText("We held back:")).toBeNull();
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
    expect(screen.getByText(/The data runs only to 3 Nov 2026, so this covers 6 days\./)).toBeTruthy();

    cleanup();
    render(<ReportView report={report()} />);
    expect(screen.queryByText(/The data runs only to/)).toBeNull();
  });

  it("an_answer_about_other_days_than_asked_says_so_first", () => {
    // Ask, about a month: the month shows no clear change, one update inside it does.
    const found = report({
      scope: "question",
      window: { start: "2026-10-13", end: "2026-10-26" },
      asked: { start: "2026-10-01", end: "2026-10-31", before: 53, after: 46 },
    });
    const { container } = render(<ReportView report={found} />);
    const note = container.querySelector(".answer .report-asked");
    expect(note?.textContent).toBe(
      "From 1 to 31 October 2026 as a whole, nothing clearly changed (53% to 46%). The days from " +
        "the update of 13 October did, so this answer is about them.",
    );

    cleanup();
    expect(render(<ReportView report={report()} />).container.querySelector(".report-asked")).toBeNull();
  });

  it("basic_report_says_so", () => {
    render(<ReportView report={report({ basic: true, model_ids: {} })} />);
    const text = detailsOf("What the numbers say").textContent;
    expect(text).toContain("No AI model answered when this report was due");
    expect(text).toContain("Written without an AI, from data version 42");
    expect(text).not.toContain("An AI wrote these sentences");
  });

  it("a_report_without_a_sentence_doesnt_announce_one", () => {
    render(<ReportView report={report({ claims: [], withheld: { V2: 2 } })} />);
    const text = detailsOf("What the numbers say").textContent;
    expect(text).toContain("The AI wrote no sentence we can show for these days.");
    expect(text).toContain("2 claims with a number that didn't match the data");
    expect(text).not.toContain("An AI wrote these sentences");
    expect(text).not.toContain("Written by");
  });

  it("a_basic_answer_says_to_ask_again", () => {
    const basic = report({ basic: true, model_ids: {}, scope: "question" });
    render(<ReportView report={basic} />);
    const text = detailsOf("What the numbers say").textContent;
    expect(text).toContain("No AI model answered this question");
    expect(text).toContain("Ask it again in a while");
    expect(text).not.toContain("next update");
  });

  it("the_words_before_a_click_stay_under_300", () => {
    const { container } = render(<ReportView report={report()} verdict={sampleVerdict()} />);
    for (const details of container.querySelectorAll("details")) details.remove();
    expect((container.textContent ?? "").split(/\s+/).length).toBeLessThan(300);
  });
});
