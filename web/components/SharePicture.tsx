import { dayRange } from "@/lib/levelWords";
import type { RecentShare } from "@/lib/recent";

/** The line's pieces, in percent of the picture; a day without a share starts a new one. */
function pieces(points: RecentShare["points"]): string[] {
  const paths: string[] = [];
  let current = "";
  points.forEach(({ share }, i) => {
    if (share === null) {
      if (current) paths.push(current);
      current = "";
      return;
    }
    const x = (100 * (i + 0.5)) / points.length;
    current += `${current ? "L" : "M"}${x.toFixed(2)} ${(100 * (1 - share)).toFixed(2)}`;
  });
  return current ? [...paths, current] : paths;
}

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
        <div className="picture-scale" aria-hidden="true">
          <span style={{ top: "0%" }}>100%</span>
          <span style={{ top: "50%" }}>50%</span>
          <span style={{ top: "100%" }}>0%</span>
        </div>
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
            {[0, 50, 100].map((y) => (
              <line key={y} className="picture-grid" x1={0} x2={100} y1={y} y2={y} />
            ))}
            {usual !== null && (
              <line className="picture-usual" x1={0} x2={100} y1={100 - usual} y2={100 - usual} />
            )}
            {pieces(points).map((d) => (
              <path key={d} className="picture-share" d={d} />
            ))}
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
