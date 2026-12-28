// Path of Exile 2's big updates are known by the post that gave their hour, just before they came out
// (STUDIO_RELEASE_TITLES in ingest/patches.py). Their day is right, but the title still says "soon".

const ANNOUNCEMENTS: readonly [RegExp, string][] = [
  [/ fully releases soon\b.*$/i, " Full Release"],
  [/ launches in early access soon\b.*$/i, " Early Access Launch"],
  [/ launches\b.*\bsoon\b.*$/i, ""],
  [/(?: launch)? twitch drops\b.*$/i, ""],
];

/** The update's own name, for one known by its announcement; any other title stays as it is. */
export function updateName(title: string): string {
  for (const [ending, name] of ANNOUNCEMENTS) {
    if (ending.test(title)) return title.replace(ending, name);
  }
  return title;
}
