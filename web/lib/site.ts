// The site's pages and its one-line description, shared by the header, the footer and the
// metadata, so the three never drift apart.

export const SITE_DESCRIPTION =
  "How players' Steam reviews moved around each game's patches, updated every other night.";

export type Section = "games" | "ask" | "how";

export const NAV_LINKS: readonly { label: string; href: string; section: Section }[] = [
  { label: "Games", href: "/", section: "games" },
  { label: "Ask", href: "/ask/", section: "ask" },
  { label: "How we know", href: "/how-we-know/", section: "how" },
];

function under(pathname: string, page: string): boolean {
  return pathname === page || pathname.startsWith(`${page}/`);
}

/** The menu entry a page belongs to: a game page and its reports count as Games, and the nightly
 * checks as How we know, which links them. */
export function currentSection(pathname: string | null): Section | null {
  if (pathname === null) return null;
  if (pathname === "/" || under(pathname, "/games")) return "games";
  if (under(pathname, "/ask")) return "ask";
  if (under(pathname, "/how-we-know") || under(pathname, "/monitoring")) return "how";
  return null;
}
