import { ShareGrid, ShareLine, ShareScale } from "@/components/ShareLine";
import { dayRange } from "@/lib/levelWords";
import type { RecentShare } from "@/lib/recent";

/**
 * A game page's one picture: four months of its share, its usual level as a line across, and Steam
 * Awards week named where it is. Plain SVG drawn when the site is built; the detailed charts are
 * one click away (GameCharts).
 */
export function SharePicture({ recent, usual }: { recent: RecentShare; usual: number | null }) {
  const { awards, months, points } = recent;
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
      <div className="picture-frame">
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
            <ShareLine points={points} />
          </svg>
          {awards && (
            // Centred on its band, and kept inside the picture's edges (the label is 8rem wide).
            <span
              className="picture-awards-label"
              style={{
                left: `clamp(0px, ${awards.left + awards.width / 2}% - 4rem, 100% - 8rem)`,
              }}
            >
              Steam Awards week
            </span>
          )}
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
    </section>
  );
}
