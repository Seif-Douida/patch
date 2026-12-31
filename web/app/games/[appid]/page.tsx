import type { Metadata } from "next";
import Link from "next/link";

import { EventList } from "@/components/EventList";
import { GameCharts } from "@/components/GameCharts";
import { WatchedTitle } from "@/components/HeaderTitle";
import { LazyDetails } from "@/components/LazyDetails";
import { LevelBar } from "@/components/LevelBar";
import { MethodNote } from "@/components/MethodNote";
import { SharePicture } from "@/components/SharePicture";
import { aspectLabel, weakAspects } from "@/lib/aspects";
import { loadGame, loadIndex, loadReport } from "@/lib/data";
import { gameEvents } from "@/lib/events";
import { AWAY, FAR_AWAY, gameLevel, lastReviewDay } from "@/lib/level";
import { gameLine, gameTitle } from "@/lib/levelWords";
import { updatesOf } from "@/lib/patches";
import { recentShare } from "@/lib/recent";
import { formatDate } from "@/lib/series";
import { negativeTopics } from "@/lib/topics";
import type { Verdict } from "@/lib/types";

type Props = { params: Promise<{ appid: string }> };

export const dynamicParams = false;

export function generateStaticParams() {
  return loadIndex().games.map((game) => ({ appid: String(game.appid) }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { appid } = await params;
  return { title: loadGame(Number(appid)).name };
}

/** The verdict in a report's file: the last night's, or the one it was written under. */
function verdictOf(bundle: string): Verdict | null {
  const { report, verdict } = loadReport(bundle);
  return verdict ?? report.verdict ?? null;
}

// The page answers "where does this game stand?" first: its level in words, four months in one
// picture with what came out in them, and what negative reviews mention. The proof is one click
// away (site design, 24 Dec).
export default async function GamePage({ params }: Props) {
  const { appid } = await params;
  const game = loadGame(Number(appid));
  const index = loadIndex();
  const level = gameLevel(game.series);
  const recent = recentShare(game.series);
  const { numbered, others } = recent
    ? gameEvents(recent, game.series, updatesOf(game.patches), verdictOf)
    : { numbered: [], others: [] };
  const firstDay = game.series[0]?.date;
  const aspects = game.aspects && game.aspects.days.length > 0 ? game.aspects : null;
  const weak = weakAspects(index.aspect_model);
  const topics = negativeTopics(aspects, lastReviewDay(game.series) ?? "", weak);
  const leftOut = (aspects?.codes ?? []).filter((code) => weak.has(code));

  const events = (
    <EventList appid={game.appid} numbered={numbered} others={others} patches={game.patches} />
  );

  return (
    <div className="answer-page">
      <header className="answer">
        <WatchedTitle name={game.name}>
          <h1>
            <span className="answer-subject">
              {game.name}
              <span className="visually-hidden">: </span>
            </span>
            {gameTitle(level.state)}
          </h1>
        </WatchedTitle>
        <p className="answer-line">{gameLine(level)}</p>
      </header>

      {recent ? (
        <SharePicture recent={recent} usual={level.usual} events={numbered}>
          {events}
        </SharePicture>
      ) : (
        events
      )}

      {topics && (
        <section className="topics" aria-labelledby="topics-title">
          <h2 id="topics-title">{topics.title}</h2>
          {topics.topics.length > 0 && (
            <>
              <p className="bar-key">
                Share of the last 30 days&apos; negative reviews that mention each topic.
                {topics.topics.some((topic) => topic.usual !== null) &&
                  " The line on each bar is a typical month."}
              </p>
              <ul className="topic-bars">
                {topics.topics.map((topic) => (
                  <li key={topic.code}>
                    <span className="game-level-head">
                      <span className="game-level-name">{topic.label}</span>{" "}
                      <span className="game-level-numbers">
                        <strong>{topic.now}%</strong>
                        {topic.usual !== null && <span> usually {topic.usual}%</span>}
                      </span>
                    </span>
                    <LevelBar now={topic.now} usual={topic.usual} tone="negative" />
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>
      )}

      <section className="proof" aria-labelledby="proof-title">
        <h2 id="proof-title">How we know</h2>
        <LazyDetails summary="See it day by day, with sales and every topic">
          <GameCharts
            series={game.series}
            patches={game.patches}
            aspects={aspects}
            weak={[...weak]}
          />
        </LazyDetails>
        <details>
          <summary>Where do the numbers come from?</summary>
          <div className="proof-body">
            <p className="method-note">
              {firstDay &&
                `We have read every Steam review of the game since ${formatDate(firstDay)}, and we ` +
                  "add the new ones every other night. "}
              A typical month is the middle value of the 12 months before the last 30 days, or of
              those we have. A game less than {AWAY} points from it is at its usual level, and one{" "}
              {FAR_AWAY} points away or more is far from it. After about half a year at a new level,
              that level becomes the usual one.{" "}
              <Link href="/how-we-know/" prefetch={false}>
                How we test our reports
              </Link>
            </p>
            <p className="method-note">
              Steam Awards week never counts. A review earns part of a Steam badge that week, so
              almost every game goes up and then falls back.
            </p>
            {aspects && <MethodNote model={index.aspect_model} />}
            {topics && (
              <p className="method-note">
                Fun and enjoyment is left out of the topics: it doesn&apos;t say what is wrong.
                {leftOut.length > 0 &&
                  ` So are the ones the model finds poorly (${leftOut.map(aspectLabel).join("; ")}).`}
              </p>
            )}
          </div>
        </details>
      </section>
    </div>
  );
}
