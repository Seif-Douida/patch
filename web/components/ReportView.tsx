import Link from "next/link";
import type { ReactNode } from "react";

import { WatchedTitle } from "@/components/HeaderTitle";
import { LevelBar } from "@/components/LevelBar";
import { MethodNote } from "@/components/MethodNote";
import { aspectLabel } from "@/lib/aspects";
import { dayName } from "@/lib/levelWords";
import {
  basisLine,
  formatRange,
  groupClaims,
  joinWords,
  modelNames,
  supportLine,
  withheldLines,
} from "@/lib/reports";
import { formatDate } from "@/lib/series";
import type { AspectModel, Patch, PublicReport, ReportClaim, Verdict } from "@/lib/types";
import { updateName } from "@/lib/updateName";
import { answerLine, aroundWords, howSure, isClear, postUrl } from "@/lib/verdict";

const DAY_MS = 86_400_000;

/** "The data runs only to 3 Nov 2026, so this covers 6 days. " for a window cut at the data. */
function cutNote(report: PublicReport): string {
  if (!report.data_ends) return "";
  const days = (Date.parse(report.window.end) - Date.parse(report.window.start)) / DAY_MS + 1;
  return `The data runs only to ${formatDate(report.data_ends)}, so this covers ${days} days. `;
}

/** What came out close to the change, and what being close is worth. */
function AroundSection({ verdict, patches }: { verdict: Verdict; patches: readonly Patch[] }) {
  if (verdict.around.length === 0 && verdict.around_note === null) return null;
  return (
    <section aria-labelledby="around-title">
      <h2 id="around-title">
        {verdict.start_first ? "What came out around then" : "What came out in these days"}
      </h2>
      {verdict.around.length > 0 && (
        <ul className="around-list">
          {verdict.around.map((item) => {
            const url = postUrl(patches, item.gid);
            const title = item.kind === "update" && item.title ? updateName(item.title) : item.title;
            const words = title ?? (url ? "Read the post" : null);
            return (
              <li key={`${item.kind}-${item.day}`}>
                <span className="around-day">{dayName(item.day)}</span>
                <span>
                  <strong>{aroundWords(item)}</strong>
                  {words && (
                    <span className="around-title">
                      {url ? (
                        <a href={url} rel="noopener noreferrer">
                          {words}
                        </a>
                      ) : (
                        words
                      )}
                    </span>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      )}
      {verdict.around_more > 0 && <p className="around-note">And {verdict.around_more} more.</p>}
      {verdict.around_note && <p className="around-note">{verdict.around_note}</p>}
    </section>
  );
}

/** The complaints that moved with the share: the bar is now, the line on it is before. */
function ComplaintSection({ verdict }: { verdict: Verdict }) {
  const { complaints, complaints_note: note } = verdict;
  if (complaints.length === 0 && note === null) return null;
  const grew = (verdict.after ?? 0) < (verdict.before ?? 0);
  return (
    <section aria-labelledby="complaints-title">
      <h2 id="complaints-title">
        {complaints.length === 0
          ? "What players complain about"
          : grew
            ? "Complaints that grew"
            : "Complaints that shrank"}
      </h2>
      {complaints.length === 0 ? (
        <p className="around-note">{note}</p>
      ) : (
        <>
          <p className="bar-key">In every 100 reviews. The line on each bar is the two weeks before.</p>
          <ul className="topic-bars">
            {complaints.map(({ aspect, before, after }) => (
              <li key={aspect}>
                <span className="game-level-head">
                  <span className="game-level-name">{aspectLabel(aspect)}</span>{" "}
                  <span className="game-level-numbers">
                    <strong>{Math.round(after)}</strong> <span>from {Math.round(before)}</span>
                  </span>
                </span>
                <LevelBar now={after} usual={before} tone="negative" />
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}

function Claim({ claim }: { claim: ReportClaim }) {
  const support = basisLine(claim.based_on) ?? supportLine(claim.supported_by);
  return (
    <li className="claim">
      <span className="claim-tick" aria-hidden="true">
        ✓
      </span>
      <span className="visually-hidden">Verified: </span>
      <span className="claim-text">{claim.text}</span>
      {support && <span className="claim-support"> {support}</span>}
    </li>
  );
}

function writerNote({ basic, scope }: PublicReport): string {
  if (!basic) {
    return (
      "A language model wrote these sentences, and a program checked each one against the data " +
      "before it was shown."
    );
  }
  return scope === "question"
    ? "No language model answered this question, so it gives the core numbers only. Ask it again " +
        "in a while."
    : "No language model answered when this report was due, so it gives the core numbers only. " +
        "It is written again at the next update.";
}

/** Each verified claim under what it rests on, and what the verifier withheld, as counts only. */
function Claims({ report }: { report: PublicReport }) {
  const withheld = withheldLines(report.withheld);
  const models = modelNames(report);
  const written = !report.basic && models.length > 0;
  return (
    <>
      <p className="method-note">
        {cutNote(report)}
        {writerNote(report)}
      </p>
      {groupClaims(report).map(({ title, claims }) => (
        <section key={title} className="report-claims">
          <h3>{title}</h3>
          <ul>
            {claims.map((claim) => (
              <Claim key={claim.claim_id} claim={claim} />
            ))}
          </ul>
        </section>
      ))}
      {withheld.length > 0 && (
        <div className="report-withheld">
          <p>The check withheld:</p>
          <ul>
            {withheld.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="method-note">
        Written {written ? `by ${joinWords(models)}` : "without a language model"}, from data
        version {report.data_version} with prompt version {report.prompt_version}.
      </p>
    </>
  );
}

// Counted on 26 December 2026 on 7,358 ordinary days and 181 updates of our games (evals/dates/):
// 5.5% and 18% are followed by a clear change.
function Method({ model }: { model: AspectModel | null | undefined }) {
  return (
    <>
      <p className="method-note">
        We compare the positive reviews of these days with those of the two weeks before. A change
        is clear from 5 points, and only when it is more than the game moves by itself in weeks
        without an update. About 1 in 5 of the updates we checked is followed by a clear change,
        and so is about 1 in 18 ordinary days.{" "}
        <Link href="/how-we-know/" prefetch={false}>
          How we test our reports
        </Link>
      </p>
      <p className="method-note">
        Steam Awards week isn&apos;t counted in the days before, because it lifts almost every
        game. When something came out close to a change, we list it and say how often that happens
        anyway.
      </p>
      <MethodNote model={model} />
    </>
  );
}

type Props = {
  report: PublicReport;
  verdict?: Verdict | null;
  heading?: "h1" | "h2";
  fallbackTitle?: string;
  game?: { appid: number; name: string };
  picture?: ReactNode;
  patches?: readonly Patch[];
  model?: AspectModel | null;
};

/**
 * A report: what changed, since when, and what came out around then; the claims and the method
 * open on a click. Used for updates' pages and, from the API, for Ask's answers. `verdict` is the
 * last night's, which can be newer than the report (they are rewritten a few a night); without it
 * the report's own shows, and a report from before the verdicts keeps its summary. `game` is for a
 * page of its own: an answer already sits under its game.
 */
export function ReportView({
  report,
  verdict,
  heading: Heading = "h2",
  fallbackTitle = "What the reviews show",
  game,
  picture,
  patches = [],
  model,
}: Props) {
  const shown = verdict ?? report.verdict ?? null;
  const clear = shown !== null && isClear(shown.level);
  const title = <Heading className="report-title">{shown ? shown.title : fallbackTitle}</Heading>;
  return (
    <article className="answer-page report">
      <header className="answer">
        <p className="report-where">
          {game && (
            <>
              <Link href={`/games/${game.appid}/`} prefetch={false}>
                {game.name}
              </Link>
              {", "}
            </>
          )}
          {formatRange(report.window.start, report.window.end)}
        </p>
        {game ? <WatchedTitle name={game.name}>{title}</WatchedTitle> : title}
        <p className="answer-line">{shown ? answerLine(shown) : report.summary}</p>
      </header>

      {picture}

      {clear && (
        <div className="report-columns">
          <AroundSection verdict={shown} patches={patches} />
          <ComplaintSection verdict={shown} />
          {shown.also.length > 0 && (
            <section aria-labelledby="also-title">
              <h2 id="also-title">What else we saw</h2>
              <ul className="also-list">
                {shown.also.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </section>
          )}
          <section className="report-sure" aria-labelledby="sure-title">
            <h2 id="sure-title">How sure are we?</h2>
            {howSure(shown).map((line) => (
              <p key={line}>{line}</p>
            ))}
          </section>
        </div>
      )}

      <section className="proof" aria-label="How we know">
        <details>
          <summary>What the numbers and reviews say</summary>
          <div className="proof-body">
            <Claims report={report} />
          </div>
        </details>
        <details>
          <summary>How we measured this</summary>
          <div className="proof-body">
            <Method model={model} />
          </div>
        </details>
      </section>
    </article>
  );
}
