import Link from "next/link";

import { LevelBar } from "@/components/LevelBar";
import { loadGame, loadIndex } from "@/lib/data";
import { gameLevel, type Level } from "@/lib/level";
import { awardsNote, awayLine, gamesLine, gamesTitle, isAway, unknownLine } from "@/lib/levelWords";

type Game = { appid: number; name: string; level: Level };

const gap = ({ level }: Game) => Math.abs((level.now ?? 0) - (level.usual ?? 0));

// The games list answers one question: which games need a look? Those away from their usual level
// come first, furthest first; the others follow by name, without comment (site design, 24 Dec).
export default function Home() {
  const games: Game[] = loadIndex()
    .games.map(({ appid, name }) => ({ appid, name, level: gameLevel(loadGame(appid).series) }))
    .sort((a, b) => a.name.localeCompare(b.name, "en"));
  const away = games.filter(({ level }) => isAway(level)).sort((a, b) => gap(b) - gap(a));
  const usual = games.filter(({ level }) => level.state === "usual");
  const unknown = games.filter(({ level }) => level.state === "new" || level.state === "few");
  const note = awardsNote(games);

  return (
    <div className="answer-page">
      <header className="answer">
        <p className="answer-subject">
          Steam reviews of {games.length} {games.length === 1 ? "game" : "games"}, read every other
          night
        </p>
        <h1>{gamesTitle(games)}</h1>
        <p className="answer-line">{gamesLine([...away, ...usual, ...unknown])}</p>
        {note && (
          <p className="awards-note">
            <strong>{note.lead}</strong> <span>{note.rest}</span>
          </p>
        )}
      </header>

      {away.length > 0 && (
        <section aria-labelledby="away-title">
          <h2 id="away-title">Away from their usual level</h2>
          <BarKey />
          <ul className="away-games">
            {away.map((game) => (
              <li key={game.appid}>
                <GameLink game={game}>
                  <span className="game-line">{awayLine(game.level)}</span>
                </GameLink>
              </li>
            ))}
          </ul>
        </section>
      )}

      {usual.length > 0 && (
        <section aria-labelledby="usual-title">
          <h2 id="usual-title">At their usual level</h2>
          {away.length === 0 && <BarKey />}
          <ul className="usual-games">
            {usual.map((game) => (
              <li key={game.appid}>
                <GameLink game={game} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {unknown.length > 0 && (
        <section aria-labelledby="unknown-title">
          <h2 id="unknown-title">Can&apos;t be judged yet</h2>
          <ul className="unknown-games">
            {unknown.map(({ appid, name, level }) => (
              <li key={appid}>
                <Link href={`/games/${appid}/`} prefetch={false}>
                  {name}
                </Link>{" "}
                <span className="game-line">{unknownLine(level)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function BarKey() {
  return (
    <p className="bar-key">
      Share of the reviews that recommend the game, over the last 30 days. The line on each bar is
      the game&apos;s typical month.
    </p>
  );
}

function GameLink({ game, children }: { game: Game; children?: React.ReactNode }) {
  const { now, usual } = game.level;
  return (
    // No prefetch: Next's static export misnames the prefetch files of dynamic routes, so
    // prefetching only produces 404s; a click loads the page normally.
    <Link href={`/games/${game.appid}/`} className="game-level" prefetch={false}>
      <span className="game-level-head">
        <span className="game-level-name">{game.name}</span>{" "}
        <span className="game-level-numbers">
          <strong>{now}%</strong> <span>usually {usual}%</span>
        </span>
      </span>
      <LevelBar now={now ?? 0} usual={usual} />
      {children}
    </Link>
  );
}
