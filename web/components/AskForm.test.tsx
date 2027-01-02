import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { askableGames } from "@/lib/ask";
import type { AskData } from "@/lib/askData";
import type { GameSummary, PublicReport, SiteIndex } from "@/lib/types";
import { quietVerdict, sampleVerdict } from "@/lib/verdict.fixture";

import { AskForm } from "./AskForm";

const API = "https://api.example.test";
const GAMES = [
  { appid: 900001, name: "Example Arena (sample data)" },
  { appid: 900002, name: "Example Colony (sample data)" },
];

const REPORT: PublicReport = {
  report_id: "q-1a2b3c4d5e6f",
  appid: 900002,
  scope: "question",
  bundle_id: "5011",
  horizon: 14,
  question: "What changed after the latest update?",
  window: { start: "2026-07-02", end: "2026-07-15" },
  data_version: 42,
  model_ids: { scope: "model-a", gather: "model-a", draft: "model-a", summary: "model-a" },
  prompt_version: "5a3c9e1f0b72",
  summary: "Reviews stayed about as positive after the patch; a sale ran over the same days.",
  confidence: "medium",
  basic: false,
  hypotheses: (["H1", "H2", "H3", "H4", "H5"] as const).map((code) => ({
    code,
    status: code === "H2" ? "supported" : "inconclusive",
    rule: `${code}.test`,
    evidence: {},
  })),
  findings: [{ title: "The sale", hypothesis: "H2", claim_ids: ["c1"] }],
  claims: [
    {
      claim_id: "c1",
      text: "Reviews per day doubled during the sale, from 45 to 92.",
      claim_type: "comparative",
      value: 47,
      unit: "reviews",
      reworded: false,
      supported_by: null,
    },
  ],
  withheld: {},
  rule_pass_rates: {},
  verdict: quietVerdict(),
};

// What the build writes for the game: 28 days before the answer's, then the answer's own.
const DATA: AskData = {
  days: Array.from({ length: 42 }, (_, i) => [
    new Date(Date.UTC(2026, 5, 4 + i)).toISOString().slice(0, 10),
    100,
    i < 28 ? 62 : 63,
  ]),
  posts: ["https://example.com/news/5011"],
  updates: [{ bundle: "5011", title: "Patch 0.9.4", url: "https://example.com/news/5011" }],
};

function json(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/** A fetch whose /health and /ask answers the test decides; it records every call. */
function api(answers: {
  health?: () => Promise<Response>;
  ask?: () => Promise<Response>;
  data?: () => Promise<Response>;
}) {
  const calls: { url: string; init?: RequestInit }[] = [];
  const fetcher = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/health")) {
      return (answers.health ?? (async () => json(200, { status: "ok" })))();
    }
    if (String(url).startsWith("/ask/data/")) {
      return (answers.data ?? (async () => json(200, DATA)))();
    }
    return (answers.ask ?? (async () => json(200, { data_version: 42, report: REPORT })))();
  });
  return { fetcher: fetcher as unknown as typeof fetch, calls };
}

function ask(question: string, game = "Example Colony (sample data)") {
  fireEvent.change(screen.getByLabelText("Game"), {
    target: { value: String(GAMES.find((g) => g.name === game)?.appid) },
  });
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("AskForm", () => {
  afterEach(cleanup);

  it("shows_warming_up_until_the_api_answers", async () => {
    let wake: (response: Response) => void = () => undefined;
    const { fetcher, calls } = api({
      health: () => new Promise<Response>((resolve) => (wake = resolve)),
    });
    render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} warmDelayMs={0} />);
    expect(calls).toEqual([]); // the page alone doesn't wake the API

    fireEvent.focus(screen.getByLabelText("Question")); // the visitor starts: wake it now

    expect(calls[0]?.url).toBe(`${API}/health`);
    expect(await screen.findByText(/^Waking the server/)).toBeTruthy();
    wake(json(200, { status: "ok" }));
    await waitFor(() => expect(screen.queryByText(/^Waking the server/)).toBeNull());
  });

  it("shows_the_wait_until_the_answer", async () => {
    let answer: (response: Response) => void = () => undefined;
    const { fetcher } = api({ ask: () => new Promise<Response>((resolve) => (answer = resolve)) });
    const { container } = render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);

    ask("What changed after the latest update?");

    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("Working on your answer."));
    expect(screen.getByText("Reading your question")).toBeTruthy();
    expect(container.textContent).not.toContain("Working on it");

    answer(json(200, { data_version: 42, report: REPORT }));

    expect(await screen.findByRole("region", { name: "Answer" })).toBeTruthy();
    expect(container.querySelector(".ask-wait")).toBeNull();
  });

  it("the_warming_notice_never_shows_beside_the_wait", async () => {
    const { fetcher } = api({ health: () => new Promise<Response>(() => undefined), ask: () => new Promise<Response>(() => undefined) });
    const { container } = render(
      <AskForm games={GAMES} apiUrl={API} fetcher={fetcher} warmDelayMs={0} />,
    );

    ask("What changed after the latest update?");
    await new Promise((resolve) => setTimeout(resolve, 20)); // the slow-wake timer has fired

    expect(container.querySelector(".ask-wait")).not.toBeNull();
    expect(screen.queryByText(/^Waking the server/)).toBeNull();
  });

  it("a_second_question_starts_the_wait_again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let asked = 0;
      let answer: (response: Response) => void = () => undefined;
      const { fetcher } = api({
        ask: () => {
          asked += 1;
          return asked === 1
            ? new Promise<Response>((resolve) => (answer = resolve))
            : new Promise<Response>(() => undefined);
        },
      });
      const { container } = render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);

      ask("What changed after the latest update?");
      await waitFor(() => expect(container.querySelector(".ask-wait")).not.toBeNull());
      act(() => {
        vi.advanceTimersByTime(5_000);
      });
      expect(screen.getByText("Pulling the review numbers")).toBeTruthy();
      answer(json(200, { data_version: 42, report: REPORT }));
      await screen.findByRole("region", { name: "Answer" });

      ask("What do players complain about?");

      await waitFor(() => expect(container.querySelector(".ask-wait")).not.toBeNull());
      expect(screen.getByText("Reading your question")).toBeTruthy();
      expect(screen.getByText("0 s")).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("renders_the_answer_as_a_report", async () => {
    const { fetcher, calls } = api({
      ask: async () =>
        json(200, { data_version: 42, report: REPORT, questions_left: 2, questions_per_hour: 3 }),
    });
    render(<AskForm games={GAMES} apiUrl={`${API}/`} fetcher={fetcher} />);
    expect(screen.getByText(/^Each visitor can ask a few questions an hour/)).toBeTruthy();

    ask("What changed after the latest update?");

    const answer = await screen.findByRole("region", { name: "Answer" });
    expect(within(answer).getByRole("heading", { name: "No clear change" })).toBeTruthy();
    expect(within(answer).getByText(/doubled during the sale/)).toBeTruthy();
    expect(screen.getByText("2 of 3 questions left this hour")).toBeTruthy();
    const post = calls.find((call) => call.url === `${API}/ask`);
    expect(post?.init?.method).toBe("POST");
    expect(JSON.parse(String(post?.init?.body))).toEqual({
      appid: 900002,
      question: "What changed after the latest update?",
    });
  });

  it("the_answer_names_its_game_and_is_announced", async () => {
    const { fetcher } = api({});
    render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);
    ask("What changed after the latest update?");
    const answer = await screen.findByRole("region", { name: "Answer" });

    // Picking another game for the next question leaves this answer's own.
    fireEvent.change(screen.getByLabelText("Game"), { target: { value: "900001" } });

    const game = within(answer).getByRole("link", { name: "Example Colony (sample data)" });
    expect(game.getAttribute("href")).toMatch(/^\/games\/900002\/?$/);
    expect(game.parentElement?.textContent).toBe(
      "Example Colony (sample data), 2 Jul to 15 Jul 2026",
    );
    expect(
      within(answer).getByText("You asked: What changed after the latest update?"),
    ).toBeTruthy();
    expect(screen.getByRole("status").textContent).toBe("The answer is below.");
  });

  it("the_answer_has_the_reports_picture_and_links_the_studios_posts", async () => {
    const verdict = sampleVerdict();
    const { fetcher, calls } = api({
      ask: async () => json(200, { data_version: 42, report: { ...REPORT, verdict } }),
    });
    render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);
    ask("What changed after the latest update?");
    const answer = await screen.findByRole("region", { name: "Answer" });

    expect(calls.map((call) => call.url)).toContain("/ask/data/900002.json");
    const picture = within(answer).getByRole("region", { name: "The share day by day" });
    expect(within(picture).getByRole("img").getAttribute("aria-label")).toContain(
      "It was 85% in the two weeks before 2 July and 65% from that day on.",
    );
    const links = within(answer).getAllByRole("link", { name: "Patch 0.9.4" });
    expect(links.map((link) => link.getAttribute("href"))).toEqual([
      "https://example.com/news/5011", // the update the question is about
      "https://example.com/news/5011", // the same one, in the list of what came out
    ]);
  });

  it("an_answer_shows_without_its_picture_when_the_games_days_cant_be_read", async () => {
    const failures = [
      async () => json(404, {}),
      async () => Promise.reject(new TypeError("Failed to fetch")),
      async () => new Response("<html>", { status: 200 }),
    ];
    for (const data of failures) {
      const { fetcher } = api({ data });
      render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);
      ask("What changed after the latest update?");

      const answer = await screen.findByRole("region", { name: "Answer" });
      expect(within(answer).getByRole("heading", { name: "No clear change" })).toBeTruthy();
      expect(within(answer).queryByRole("img")).toBeNull();
      cleanup();
    }
  });

  it("an_answer_waits_no_longer_for_its_picture", async () => {
    const { fetcher } = api({ data: () => new Promise<Response>(() => undefined) });
    render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} pictureWaitMs={0} />);
    ask("What changed after the latest update?");
    expect(await screen.findByRole("region", { name: "Answer" })).toBeTruthy();
  });

  it("the_suggestions_promise_no_cause", () => {
    render(<AskForm games={GAMES} apiUrl={API} />);
    const names = within(screen.getByRole("list", { name: "Try" }))
      .getAllByRole("button")
      .map((button) => button.textContent);
    expect(names).toEqual([
      "What changed last month?",
      "What changed after the latest update?",
      "What do players complain about?",
    ]);
  });

  it("shows_limits_and_refusals_in_plain_words", async () => {
    const cases: [() => Promise<Response>, string][] = [
      [
        async () => json(200, { data_version: 42, refusal: "Ask about at most 92 days at a time." }),
        "Ask about at most 92 days at a time.",
      ],
      [
        async () =>
          json(
            429,
            { detail: "You've asked 3 questions this hour; try again in 60 minutes." },
            { "Retry-After": "3600" },
          ),
        "You've asked 3 questions this hour; try again in 60 minutes.",
      ],
      [
        async () =>
          json(503, { detail: "Ask is unavailable right now; the nightly reports are still here." }),
        "Ask is unavailable right now; the nightly reports are still here.",
      ],
      [
        async () => Promise.reject(new TypeError("Failed to fetch")),
        "The server didn't answer. Try again in a minute.",
      ],
    ];
    for (const [answer, words] of cases) {
      const { fetcher } = api({ ask: answer });
      render(<AskForm games={GAMES} apiUrl={API} fetcher={fetcher} />);

      ask("Why did reviews drop over the whole of last year?");

      // One live region carries progress and outcomes, so screen readers hear them.
      await waitFor(() => expect(screen.getByRole("status").textContent).toContain(words));
      expect(screen.queryByRole("region", { name: "Answer" })).toBeNull();
      cleanup();
    }

    // An answer that never comes ends the wait.
    const never = vi.fn(
      (url: string, init?: RequestInit) =>
        new Promise<Response>((_, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new DOMException("", "AbortError")));
        }),
    );
    render(
      <AskForm
        games={GAMES}
        apiUrl={API}
        fetcher={never as unknown as typeof fetch}
        timeoutMs={5}
      />,
    );
    ask("What changed last month?");
    const late = "The server took too long to answer. Try again in a minute.";
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe(late));
    cleanup();

    // Without an API address (a build without NEXT_PUBLIC_API_URL), Ask says so up front.
    render(<AskForm games={GAMES} apiUrl={null} />);
    expect(screen.getByText(/^Ask doesn't work on this copy of the site/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Ask" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("only_tracked_games_are_offered", () => {
    const game = (appid: number, name: string, first: string | null): GameSummary => ({
      appid,
      name,
      genres: [],
      first_date: first,
      last_date: first,
      latest: null,
    });
    const index = {
      schema_version: 6,
      data_version: 42,
      generated_at: "2026-09-29T03:32:00Z",
      attribution: "Data from Steam",
      games: [
        game(900002, "Example Colony (sample data)", "2026-06-01"),
        game(900003, "Example Newcomer (sample data)", null), // no reviews collected yet
        game(900001, "Example Arena (sample data)", "2026-06-01"),
      ],
    } satisfies SiteIndex;

    render(<AskForm games={askableGames(index)} apiUrl={API} />);

    const options = within(screen.getByLabelText("Game")).getAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([
      "Example Arena (sample data)",
      "Example Colony (sample data)",
    ]);
  });
});
