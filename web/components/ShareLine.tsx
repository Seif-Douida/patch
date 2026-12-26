import type { SharePoint } from "@/lib/series";

/** The line's pieces, in percent of the picture; a day without a share starts a new one. */
function pieces(points: readonly SharePoint[]): string[] {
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

/** The positive share, in the same blue line on every picture. */
export function ShareLine({ points }: { points: readonly SharePoint[] }) {
  return pieces(points).map((d) => <path key={d} className="picture-share" d={d} />);
}

/** What the picture's height means. */
export function ShareScale() {
  return (
    <div className="picture-scale" aria-hidden="true">
      <span style={{ top: "0%" }}>100%</span>
      <span style={{ top: "50%" }}>50%</span>
      <span style={{ top: "100%" }}>0%</span>
    </div>
  );
}

export function ShareGrid() {
  return [0, 50, 100].map((y) => (
    <line key={y} className="picture-grid" x1={0} x2={100} y1={y} y2={y} />
  ));
}
