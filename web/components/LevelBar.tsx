type Props = {
  now: number; // whole percent
  usual: number | null;
  tone?: "positive" | "negative"; // negative reviews are red, as everywhere on the site
};

/**
 * The site's one visual rule: the bar is now, the line on it is what is usual. The numbers always
 * stand beside it as text, so screen readers skip it.
 */
export function LevelBar({ now, usual, tone = "positive" }: Props) {
  return (
    <span className={`level-bar level-bar-${tone}`} aria-hidden="true">
      <span className="level-bar-now" style={{ width: `${now}%` }} />
      {usual !== null && <span className="level-bar-usual" style={{ left: `${usual}%` }} />}
    </span>
  );
}
