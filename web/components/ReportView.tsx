import Link from "next/link";
import type { ReactNode } from "react";

import { WatchedTitle } from "@/components/HeaderTitle";
import { LevelBar } from "@/components/LevelBar";
import { MethodNote } from "@/components/MethodNote";
import { aspectLabel } from "@/lib/aspects";
import { dayName } from "@/lib/levelWords";
import {
  basisLine,
  fileClaims,
  formatRange,
  joinWords,
  modelNames,
  supportLine,
  withheldLines,
} from "@/lib/reports";
import { formatDate } from "@/lib/series";
import type { AspectModel, Patch, PublicReport, ReportClaim, Said, Verdict } from "@/lib/types";
import { answerLine, aroundWords, howSure, isClear, postUrl } from "@/lib/verdict";

const DAY_MS = 86_400_000;
const COUNTED_AT_MOST = 500; // agent/said.py's COUNT: past it, the reviews are a random sample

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
            const words = item.title ?? (url ? "Read the post" : null);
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

/** "on 500 of the 4,772 negative reviews long enough to read, picked at random" */
function countedOn({ counted, total }: Said): string {
  const reviews = "negative reviews long enough to read";
  if (counted === total) return `on all ${total.toLocaleString("en-US")} ${reviews}`;
  const some = `on ${counted} of the ${total.toLocaleString("en-US")} ${reviews}`;
  return total > COUNTED_AT_MOST ? `${some}, picked at random` : some;
}

/** What the negative reviews complain about, in plain sentences, each with its count. */
function PlayersSection({ said }: { said: Said }) {
  return (
    <section className="players-say" aria-labelledby="players-title">
      <h2 id="players-title">What players say</h2>
      {!said.grew && (
        <p>
          These are the most common complaints. Counted in all reviews, good and bad, none of them
          clearly grew.
        </p>
      )}
      <p className="bar-key">
        In every 100 negative reviews. The line on each bar is the two weeks before.
      </p>
      <ul className="topic-bars">
        {said.points.map(({ text, share, before }) => (
          <li key={text}>
            <span className="game-level-head">
              <span className="game-level-name">{text}</span>{" "}
              <span className="game-level-numbers">
                <strong>{share}</strong>
                {before !== null && <span> from {before}</span>}
              </span>
            </span>
            <LevelBar now={share} usual={before} tone="negative" />
          </li>
        ))}
      </ul>
      <p className="bar-key">
        Counted by an AI {countedOn(said)}. It&apos;s what players say, not a cause we found.
      </p>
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

/** Each verified claim under its finding, and what the verifier withheld, as counts only. */
function Claims({ report }: { report: PublicReport }) {
  const { filed, unfiled } = fileClaims(report);
  const groups = unfiled.length > 0 ? [...filed, { title: "Also found", claims: unfiled }] : filed;
  const withheld = withheldLines(report.withheld);
  const models = modelNames(report);
  const written = !report.basic && models.length > 0;
  return (
    <>
      <p className="method-note">
        {cutNote(report)}
        {writerNote(report)}
      </p>
      {groups.map(({ title, claims }) => (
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
function Method({ model, said }: { model: AspectModel | null | undefined; said: boolean }) {
  return (
    <>
      <p className="method-note">
        We compare the positive reviews of these days with those of the two weeks before. A change
        is clear from 5 points, and only when it is more than the game moves by itself in weeks
        without an update. About 1 in 5 of the updates we checked is followed by a clear change,
        and so is about 1 in 18 ordinary days.
      </p>
      <p className="method-note">
        Steam Awards week isn&apos;t counted in the days before, because it lifts almost every
        game. When something came out close to a change, we list it and say how often that happens
        anyway.
      </p>
      {said && (
        <p className="method-note">
          What players say: one AI model reads 100 negative reviews and writes what they complain
          about, then another checks up to {COUNTED_AT_MOST} reviews for each sentence. We show a
          sentence when at least 10 in every 100 negative reviews say it, and more than before. When
          no complaint grew, we say so and show the most common ones.
        </p>
      )}
      <MethodNote model={model} />
    </>
  );
}

type Props = {
  report: PublicReport;
  verdict?: Verdict | null;
  said?: Said | null;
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
 * the report's own shows, and a report from before the verdicts keeps its summary. `said` is there
 * on a clear fall whose negative reviews were counted. `game` is for a
 * page of its own: an answer already sits under its game.
 */
export function ReportView({
  report,
  verdict,
  said,
  heading: Heading = "h2",
  fallbackTitle = "What the reviews show",
  game,
  picture,
  patches = [],
  model,
}: Props) {
  const shown = verdict ?? report.verdict ?? null;
  const clear = shown !== null && isClear(shown.level);
  const players = clear && said && said.points.length > 0 ? said : null;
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
          {players && <PlayersSection said={players} />}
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
            <Method model={model} said={players !== null} />
          </div>
        </details>
      </section>
    </article>
  );
}
