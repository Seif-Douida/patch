import type { Metadata } from "next";

import { GameCharts } from "@/components/GameCharts";
import { WatchedTitle } from "@/components/HeaderTitle";
import { LazyDetails } from "@/components/LazyDetails";
import { LevelBar } from "@/components/LevelBar";
import { EstimateNote, MethodNote } from "@/components/MethodNote";
import { PatchList } from "@/components/PatchList";
import { SharePicture } from "@/components/SharePicture";
import { aspectLabel, weakAspects } from "@/lib/aspects";
import { loadGame, loadIndex } from "@/lib/data";
import { AWAY, FAR_AWAY, gameLevel, lastReviewDay } from "@/lib/level";
import { gameLine, gameTitle } from "@/lib/levelWords";
import { recentShare } from "@/lib/recent";
import { formatDate } from "@/lib/series";
import { negativeTopics } from "@/lib/topics";

type Props = { params: Promise<{ appid: string }> };

export const dynamicParams = false;

export function generateStaticParams() {
  return loadIndex().games.map((game) => ({ appid: String(game.appid) }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { appid } = await params;
  return { title: loadGame(Number(appid)).name };
}

// The page answers "where does this game stand?" first: its level in words, four months in one
// picture, and what negative reviews mention. The proof is one click away (site design, 24 Dec).
// The patch list keeps its shape until the verdicts exist.
export default async function GamePage({ params }: Props) {
  const { appid } = await params;
  const game = loadGame(Number(appid));
  const index = loadIndex();
  const level = gameLevel(game.series);
  const recent = recentShare(game.series);
  const firstDay = game.series[0]?.date;
  const aspects = game.aspects && game.aspects.days.length > 0 ? game.aspects : null;
  const weak = weakAspects(index.aspect_model);
  const topics = negativeTopics(aspects, lastReviewDay(game.series) ?? "", weak);
  const leftOut = (aspects?.codes ?? []).filter((code) => weak.has(code));
  // The first day with a price snapshot: discounts before it aren't known.
  const discountsFrom = game.series.find((day) => day.discount !== null)?.date ?? null;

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

      {recent && <SharePicture recent={recent} usual={level.usual} />}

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

      <PatchList
        appid={game.appid}
        patches={game.patches}
        aspects={aspects}
        model={index.aspect_model ?? null}
        causal={index.causal ?? null}
        discountsFrom={discountsFrom}
      />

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
              those we have. Under {AWAY} points from it, a game is at its usual level; from{" "}
              {FAR_AWAY} points, it is far from it. After about half a year at a new level, that
              level becomes the usual one.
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
            {aspects && <EstimateNote causal={index.causal} />}
          </div>
        </details>
      </section>
    </div>
  );
}
