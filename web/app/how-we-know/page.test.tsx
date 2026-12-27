import { copyFileSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { QUESTIONS } from "@/lib/answers";
import hiddenDrops from "@/lib/hiddenDrops.json";
import type { MonitoringFile, OpenAlert } from "@/lib/types";

const FIXTURES = path.resolve(__dirname, "../../fixtures");

async function renderPage(files: Record<string, unknown> = {}) {
  const dir = mkdtempSync(path.join(tmpdir(), "how-we-know-"));
  copyFileSync(path.join(FIXTURES, "index.json"), path.join(dir, "index.json"));
  for (const [name, content] of Object.entries(files)) {
    writeFileSync(path.join(dir, name), JSON.stringify(content));
  }
  vi.stubEnv("SITE_DATA_DIR", dir);
  vi.resetModules(); // the data folder is read when lib/data loads
  const { default: HowWeKnowPage } = await import("./page");
  return render(<HowWeKnowPage />);
}

function sample<T>(name: string): T {
  return JSON.parse(readFileSync(path.join(FIXTURES, name), "utf8")) as T;
}

function section(name: string | RegExp): HTMLElement {
  const found = screen.getByRole("heading", { level: 2, name }).closest("section");
  if (!found) throw new Error(`no section ${name}`);
  return found;
}

const alert = (number: number): OpenAlert => ({
  number,
  title: `alert ${number}`,
  label: "alert",
  opened_at: "2026-12-20T03:00:00Z",
});

/** The words on the page before anything is opened. */
function visibleWords(container: HTMLElement): string[] {
  const copy = container.cloneNode(true) as HTMLElement;
  for (const details of copy.querySelectorAll("details")) {
    const summary = details.querySelector("summary");
    details.replaceChildren(...(summary ? [summary] : []));
  }
  for (const element of copy.querySelectorAll("h1, h2, h3, p, li, span, strong, summary, a, dt, dd")) {
    element.append(" ");
  }
  return (copy.textContent ?? "").split(/\s+/).filter((word) => /\w/.test(word));
}

describe("How we know", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  it("the_title_says_how_we_test", async () => {
    await renderPage();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toContain(
      "We test our reports where we know the answer",
    );
  });

  it("the_picture_shows_every_drop_we_hid_and_the_days_without_one", async () => {
    await renderPage();
    const list = screen.getByRole("list", { name: "How often a report calls a clear change" });
    const rows = within(list)
      .getAllByRole("listitem")
      .map((row) => row.textContent);
    const { ordinary_days: ordinary, drops } = hiddenDrops;
    expect(rows).toEqual([
      `No drop ${Math.round((100 * ordinary.clear) / ordinary.checked)}%`,
      ...drops.map((d) => `${d.points} points ${Math.round((100 * d.clear) / d.checked)}%`),
    ]);
  });

  it("the_picture_s_title_and_its_bar_agree", async () => {
    await renderPage();
    const drop = hiddenDrops.drops.find((d) => d.points === 10);
    const share = `${Math.round((100 * (drop?.clear ?? 0)) / (drop?.checked ?? 1))}%`;
    expect(section(/^Reports see/).querySelector("h2")?.textContent).toBe(
      `Reports see ${share} of the 10-point drops`,
    );
  });

  it("each_answer_says_what_it_means_and_how_many_updates_got_it", async () => {
    await renderPage();
    const { updates } = hiddenDrops;
    const answers = section("What each answer means");
    expect(within(answers).getByText(new RegExp(`the ${updates.checked} updates`))).toBeTruthy();
    const rows = within(answers).getAllByRole("listitem");
    expect(rows.map((row) => row.querySelector(".update-level")?.textContent)).toEqual([
      "Clear change",
      "Back to usual",
      "No clear change",
      "Not enough data",
    ]);
    expect(rows.map((row) => row.querySelector(".answer-count")?.textContent)).toEqual(
      [updates.clear, updates.back, updates.none, updates.no_data].map((n) => `${n} updates`),
    );
    expect(updates.clear + updates.back + updates.none + updates.no_data).toBe(updates.checked);
  });

  it("it_says_why_no_cause_is_named_and_links_the_failed_test", async () => {
    await renderPage();
    const why = section("Why we name no cause");
    expect(why.textContent).toContain("30 games it had never seen");
    expect(within(why).getByRole("link").getAttribute("href")).toMatch(
      /\/reports\/evals\/new-games\.md$/,
    );
  });

  it("tonight_s_checks_are_answered_with_the_way_to_all_of_them", async () => {
    await renderPage({
      "monitoring.json": sample<MonitoringFile>("monitoring.json"),
      "alerts.json": [alert(1), alert(2), alert(3)],
    });
    const checks = section("Is it working now?");
    const rows = within(checks).getAllByRole("listitem");
    expect(rows).toHaveLength(4);
    Object.values(QUESTIONS).forEach((question, i) => {
      expect(rows[i]?.textContent).toContain(question);
      expect(rows[i]?.querySelector(".chip")?.textContent).toMatch(/^(Yes|No|Can't tell yet)$/);
    });
    expect(checks.textContent).toContain("Three alerts are open.");
    expect(
      within(checks).getByRole("link", { name: "See every nightly check" }).getAttribute("href"),
    ).toMatch(/^\/monitoring\/?$/);
  });

  it.each([
    [[], "No alert is open."],
    [[alert(1)], "One alert is open."],
  ])("open_alerts_are_counted_in_words %#", async (alerts, words) => {
    await renderPage({ "alerts.json": alerts });
    expect(section("Is it working now?").textContent).toContain(words);
  });

  it("without_the_night_s_checks_the_page_still_stands", async () => {
    await renderPage();
    const checks = section("Is it working now?");
    expect(within(checks).queryAllByRole("listitem")).toHaveLength(0);
    expect(within(checks).getByRole("link", { name: "See every nightly check" })).toBeTruthy();
  });

  it("the_topic_scores_come_best_first_and_say_no_person_checked_them", async () => {
    await renderPage();
    const details = screen.getByText("How good is the model that finds the topics?").closest("details");
    if (!details) throw new Error("no details");
    const scores = [...details.querySelectorAll("li strong")].map((el) => Number(el.textContent));
    expect(scores).toHaveLength(15);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(details.textContent).toContain("No person has checked");
  });

  it("without_topic_scores_that_question_isn_t_asked", async () => {
    const index = sample<Record<string, unknown>>("index.json");
    await renderPage({ "index.json": { ...index, aspect_model: null } });
    expect(screen.queryByText("How good is the model that finds the topics?")).toBeNull();
  });

  it("the_limits_and_the_full_tests_are_one_click_away", async () => {
    await renderPage();
    const limits = screen.getByText("What can't it tell you?").closest("details");
    expect(limits?.textContent).toContain("the games the rules were chosen on");
    // The games where we see the most and the least of the same drop.
    const [best, worst] = [hiddenDrops.games.at(0), hiddenDrops.games.at(-1)];
    expect(limits?.textContent).toContain(
      `${Math.round((100 * (best?.clear ?? 0)) / (best?.checked ?? 1))}% of the 10-point drops in ${best?.name}`,
    );
    expect(limits?.textContent).toContain(
      `${Math.round((100 * (worst?.clear ?? 0)) / (worst?.checked ?? 1))}% in ${worst?.name}`,
    );
    const tests = screen.getByText("Where are the full tests?").closest("details");
    const links = [...(tests?.querySelectorAll("a") ?? [])].map((a) => a.getAttribute("href"));
    expect(links.length).toBeGreaterThanOrEqual(3);
    for (const href of links) {
      const file = /^https:\/\/github\.com\/Seif-Douida\/patch\/blob\/main\/(.+)$/.exec(href ?? "");
      expect(file, href ?? "").not.toBeNull();
      // A report that moves must not leave a dead link here.
      expect(() => readFileSync(path.resolve(__dirname, "../../..", file?.[1] ?? ""))).not.toThrow();
    }
  });

  it("at_most_300_words_before_a_click", async () => {
    const { container } = await renderPage({
      "monitoring.json": sample<MonitoringFile>("monitoring.json"),
      "alerts.json": [alert(1)],
    });
    expect(visibleWords(container).length).toBeLessThanOrEqual(300);
  });

  it("no_method_name_before_a_click", async () => {
    const { container } = await renderPage();
    const words = visibleWords(container).join(" ");
    expect(words).not.toMatch(/interrupted|synthetic|placebo|F1|interval|verdict/i);
  });
});
