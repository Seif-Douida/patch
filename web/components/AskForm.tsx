"use client";

import { type FormEvent, useMemo, useRef, useState } from "react";

import {
  ASK_TIMEOUT_MS,
  type AskResponse,
  type AskableGame,
  MAX_QUESTION_CHARS,
  PICTURE_WAIT_MS,
  SUGGESTIONS,
  WARM_DELAY_MS,
  WORKING,
  apiBase,
} from "@/lib/ask";
import { type AskData, askDataPath, seriesOf } from "@/lib/askData";
import { reportShare } from "@/lib/reportPicture";
import type { AspectModel, PublicReport } from "@/lib/types";

import { AskWait } from "./AskWait";
import { ReportPicture } from "./ReportPicture";
import { ReportView } from "./ReportView";

const NO_ANSWER = "The server didn't answer. Try again in a minute.";
const TIMED_OUT = "The server took too long to answer. Try again in a minute.";
const NOT_ASKED = "That question couldn't be asked. Try rewording it.";

type Answer = { question: string; report: PublicReport; data: AskData | null };
type Left = { left: number; perHour: number };

type Props = {
  games: AskableGame[];
  apiUrl: string | null; // NEXT_PUBLIC_API_URL at build time
  model?: AspectModel | null;
  fetcher?: typeof fetch;
  warmDelayMs?: number;
  timeoutMs?: number;
  pictureWaitMs?: number;
};

/** The game's days and posts, or null: an answer shows without its picture and its links. */
async function readData(call: typeof fetch, appid: number): Promise<AskData | null> {
  try {
    const response = await call(askDataPath(appid));
    return response.ok ? ((await response.json()) as AskData) : null;
  } catch {
    return null;
  }
}

function AnswerReport({
  answer: { report, data },
  games,
  model,
}: {
  answer: Answer;
  games: AskableGame[];
  model: AspectModel | null | undefined;
}) {
  const verdict = report.verdict ?? null;
  const share = useMemo(
    () => (data ? reportShare(seriesOf(data), report.window, verdict) : null),
    [data, report.window, verdict],
  );
  return (
    <ReportView
      report={report}
      game={games.find((game) => game.appid === report.appid)}
      picture={share && <ReportPicture share={share} verdict={verdict} />}
      patches={data?.posts.map((url) => ({ url }))}
      update={data?.updates.find((update) => update.bundle === report.bundle_id)}
      model={model}
    />
  );
}

/**
 * Ask (Phase 5, design D11): pick a game, type a question or start from a suggestion; the answer
 * is a report in the same layout as an update's, from the API. The API sleeps when idle, so the
 * visitor's first move wakes it, and a slow wake-up says so.
 */
export function AskForm({
  games,
  apiUrl,
  model,
  fetcher,
  warmDelayMs = WARM_DELAY_MS,
  timeoutMs = ASK_TIMEOUT_MS,
  pictureWaitMs = PICTURE_WAIT_MS,
}: Props) {
  const base = apiBase(apiUrl);
  const call: typeof fetch = fetcher ?? ((...args) => fetch(...args));
  const [appid, setAppid] = useState(games[0]?.appid ?? 0);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [warming, setWarming] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [left, setLeft] = useState<Left | null>(null);
  const woken = useRef(false);

  function wake() {
    if (woken.current || base === null) return;
    woken.current = true;
    let answered = false;
    const slow = setTimeout(() => {
      if (!answered) setWarming(true);
    }, warmDelayMs);
    call(`${base}/health`)
      .catch(() => undefined) // a failed wake-up shows when the question is asked
      .finally(() => {
        answered = true;
        clearTimeout(slow);
        setWarming(false);
      });
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (base === null || busy) return;
    const text = question.trim();
    if (text === "") {
      setMessage("Type a question first, or pick one of the suggestions.");
      return;
    }
    wake();
    setBusy(true);
    setMessage(null);
    setAnswer(null);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const reading = readData(call, appid);
    try {
      const response = await call(`${base}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ appid, question: text }),
        signal: controller.signal,
      });
      const body = (await response.json().catch(() => ({}))) as AskResponse;
      if (typeof body.questions_left === "number" && typeof body.questions_per_hour === "number") {
        setLeft({ left: body.questions_left, perHour: body.questions_per_hour });
      }
      if (response.ok && body.report) {
        // The days were asked for with the question, so they are nearly always here by now.
        const late = new Promise<null>((resolve) => setTimeout(resolve, pictureWaitMs, null));
        const data = await Promise.race([reading, late]);
        setAnswer({ question: text, report: body.report, data });
      } else if (response.ok && body.refusal) {
        setMessage(body.refusal);
      } else {
        setMessage(typeof body.detail === "string" ? body.detail : NOT_ASKED);
      }
    } catch {
      setMessage(controller.signal.aborted ? TIMED_OUT : NO_ANSWER);
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }

  // The status is what a screen reader hears: the wait, then that the answer has come.
  const status = busy ? WORKING : answer ? "The answer is below." : message;
  const heardOnly = busy || answer !== null;

  return (
    <div className="ask">
      <form className="ask-form" onSubmit={submit}>
        <div className="ask-field">
          <label htmlFor="ask-game">Game</label>
          <select
            id="ask-game"
            value={appid}
            onChange={(event) => setAppid(Number(event.target.value))}
            onFocus={wake}
          >
            {games.map((game) => (
              <option key={game.appid} value={game.appid}>
                {game.name}
              </option>
            ))}
          </select>
        </div>
        <div className="ask-field ask-field-question">
          <label htmlFor="ask-question">Question</label>
          <textarea
            id="ask-question"
            rows={3}
            maxLength={MAX_QUESTION_CHARS}
            placeholder="What changed in the two weeks after the latest update?"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onFocus={wake}
          />
        </div>
        <div className="ask-suggestions">
          <span id="ask-try">Try</span>
          <ul aria-labelledby="ask-try">
            {SUGGESTIONS.map((suggestion) => (
              <li key={suggestion}>
                <button
                  type="button"
                  onClick={() => {
                    wake();
                    setQuestion(suggestion);
                  }}
                >
                  {suggestion}
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="ask-actions">
          <button type="submit" className="ask-submit" disabled={base === null || busy}>
            Ask
          </button>
          <p className="ask-left">
            {left === null
              ? "Each visitor can ask a few questions an hour."
              : `${left.left} of ${left.perHour} questions left this hour`}
          </p>
        </div>
      </form>

      {base === null && (
        <p className="ask-unavailable">
          Ask doesn&apos;t work on this copy of the site, because it was built without the
          server&apos;s address. The reports are on each game&apos;s page.
        </p>
      )}
      {warming && !busy && (
        <p className="ask-warming">
          Waking the server. After a quiet spell this can take up to a minute.
        </p>
      )}
      {/* The wait and the answer show the same to the eye. */}
      <p className={heardOnly ? "ask-status visually-hidden" : "ask-status"} role="status">
        {status}
      </p>
      {busy && <AskWait />}

      {answer && (
        <section className="ask-answer" aria-label="Answer">
          <p className="ask-asked">You asked: {answer.question}</p>
          <AnswerReport answer={answer} games={games} model={model} />
        </section>
      )}
    </div>
  );
}
