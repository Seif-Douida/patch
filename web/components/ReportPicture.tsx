import { ShareGrid, ShareLine, ShareScale } from "@/components/ShareLine";
import { dayName } from "@/lib/levelWords";
import type { ReportShare } from "@/lib/reportPicture";
import type { Verdict } from "@/lib/types";

/** A label that ends at its line, or starts there when another one ends before it. */
function Mark({ at, after = false, children }: { at: number; after?: boolean; children: string }) {
  const style = after ? { left: `min(${at}%, 100% - 3rem)` } : { right: `${100 - at}%` };
  return (
    <span className="picture-mark" style={style}>
      {children}
    </span>
  );
}

/**
 * A report's picture: the days compared, shaded, with the share before and after as dashed lines,
 * and the days the change started on when they aren't the update's.
 */
export function ReportPicture({ share, verdict }: { share: ReportShare; verdict: Verdict | null }) {
  const { window, before, start, awards } = share;
  const late = start !== null && start.left > window.left;
  const averages = verdict !== null && verdict.before !== null && verdict.after !== null;
  return (
    <section className="picture report-picture" aria-label="The share day by day">
      <p className="picture-caption">
        {share.daily
          ? "Share of each day's reviews that recommend the game."
          : "Share of the reviews that recommend the game, over seven days at a time."}{" "}
        The shaded days are compared with the two weeks before.
        {awards && " The grey band is Steam Awards week."}
      </p>
      <div className="picture-frame">
        <ShareScale />
        <div className="picture-plot">
          <svg
            role="img"
            aria-label={share.description}
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
          >
            <rect className="picture-window" x={window.left} y={0} width={window.width} height={100} />
            {awards && (
              <rect className="picture-awards" x={awards.left} y={0} width={awards.width} height={100} />
            )}
            {start && (
              <rect className="picture-start" x={start.left} y={0} width={start.width} height={100} />
            )}
            <ShareGrid />
            {averages && (
              <>
                <line
                  className="picture-average"
                  x1={before.left}
                  x2={before.left + before.width}
                  y1={100 - (verdict.before ?? 0)}
                  y2={100 - (verdict.before ?? 0)}
                />
                <line
                  className="picture-average"
                  x1={window.left}
                  x2={window.left + window.width}
                  y1={100 - (verdict.after ?? 0)}
                  y2={100 - (verdict.after ?? 0)}
                />
              </>
            )}
            <line className="picture-update" x1={window.left} x2={window.left} y1={0} y2={100} />
            <ShareLine points={share.points} />
          </svg>
          <Mark at={window.left} after={start !== null && !late}>
            {dayName(share.points[Math.round((window.left * share.points.length) / 100)]?.date ?? "")}
          </Mark>
          {start && (
            <Mark at={start.left} after={late}>
              It started here
            </Mark>
          )}
          {averages && (
            <span
              className="picture-number"
              data-under={share.under}
              style={{ left: `${before.left}%`, top: `${100 - (verdict.before ?? 0)}%` }}
            >
              <strong>{verdict.before}%</strong> before
            </span>
          )}
        </div>
        <div className="picture-margin">
          {averages && (
            <span className="picture-now" style={{ top: `${100 - (verdict.after ?? 0)}%` }}>
              <strong>{verdict.after}%</strong> after
            </span>
          )}
        </div>
      </div>
      <div className="picture-months picture-ends" aria-hidden="true">
        <span>{dayName(share.from)}</span>
        <span>{dayName(share.to)}</span>
      </div>
    </section>
  );
}
