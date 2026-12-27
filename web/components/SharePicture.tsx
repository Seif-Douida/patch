import type { CSSProperties, ReactNode } from "react";

import { EventNumber } from "@/components/EventList";
import { ShareGrid, ShareLine, ShareScale } from "@/components/ShareLine";
import type { GameEvent } from "@/lib/events";
import { dayRange } from "@/lib/levelWords";
import type { RecentShare } from "@/lib/recent";

type Props = {
  recent: RecentShare;
  usual: number | null;
  events: readonly GameEvent[];
  children?: ReactNode; // the rows that carry the same numbers
};

/** How high the numbers are stacked; a phone's narrower picture may need more. */
function lanesStyle(lane: number, narrow: number, names: [string, string]): CSSProperties {
  return { [names[0]]: lane, [names[1]]: narrow } as CSSProperties;
}

/**
 * A game page's one picture: four months of its share, its usual level as a line across, and a
 * number where something came out. Plain SVG drawn when the site is built; the detailed charts are
 * one click away (GameCharts).
 */
export function SharePicture({ recent, usual, events, children }: Props) {
  const { awards, months, points } = recent;
  const highest = (lanes: number[]) => Math.max(0, ...lanes);
  const range = dayRange(recent, true);
  return (
    <section className="picture" aria-labelledby="picture-title">
      <h2 id="picture-title">{recent.full ? "The last four months" : "Since its first reviews"}</h2>
      <p className="picture-caption">
        {recent.daily
          ? `Share of each day's reviews that recommend the game, ${range}.`
          : `Share of the reviews that recommend the game, ${range}. ` +
            "Each point covers seven days, because the game has few reviews a day."}
      </p>
      <div
        className="picture-frame"
        style={lanesStyle(
          highest(events.map(({ lane }) => lane)),
          highest(events.map(({ laneNarrow }) => laneNarrow)),
          ["--lanes", "--lanes-narrow"],
        )}
      >
        <ShareScale />
        <div className="picture-plot">
          <svg
            role="img"
            aria-label={recent.description}
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
          >
            {awards && (
              <rect
                className="picture-awards"
                x={awards.left}
                y={0}
                width={awards.width}
                height={100}
              />
            )}
            <ShareGrid />
            {usual !== null && (
              <line className="picture-usual" x1={0} x2={100} y1={100 - usual} y2={100 - usual} />
            )}
            {events
              .filter(({ kind }) => kind === "update")
              .map(({ number, at }) => (
                <line key={number} className="picture-update" x1={at} x2={at} y1={0} y2={100} />
              ))}
            <ShareLine points={points} />
          </svg>
          <div aria-hidden="true">
            {events.map((event) => (
              <span
                key={event.number}
                className="picture-event"
                style={{
                  left: `${event.at}%`,
                  ...lanesStyle(event.lane, event.laneNarrow, ["--lane", "--lane-narrow"]),
                }}
              >
                <EventNumber event={event} />
              </span>
            ))}
          </div>
        </div>
        <div className="picture-margin">
          {usual !== null && <span style={{ top: `${100 - usual}%` }}>usually {usual}%</span>}
        </div>
      </div>
      <div className="picture-months" aria-hidden="true">
        {months.map((month) => (
          <span key={month.label} style={{ left: `${month.at}%` }}>
            {month.label}
          </span>
        ))}
      </div>
      {children}
    </section>
  );
}
