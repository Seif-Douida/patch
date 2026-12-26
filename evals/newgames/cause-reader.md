# Instructions for the reader of the causes

_Written before any review of these games was counted. The reader is a new AI agent that gets this page and the list, and nothing else about the project's results._

Each line of the list is a game and a date on which an update of that game came out. `before` is the share of positive Steam reviews (in %) over the two ordinary weeks before that date; `after` is the share over the 7 or 14 days from that date on.

**The question, for each line:** what moved the share, by the public record?

| Answer | When |
|---|---|
| `update` | The update, or what came out with it (a season, an expansion, a price of its content), explains the change |
| `other` | Something else on those days explains it, and the update doesn't |
| `both` | The update and something else each explain part of it, and a source supports each |
| `cant_tell` | The record is too thin, or doesn't fit the direction of the change |

**How to look, the same for every line:**

1. The studio's own post for that date on Steam: what changed. Any other post in the 7 days before and the 14 days after.
2. At least three web searches: the game with "Steam reviews" and the month; the game with the update's name; the game with the month and words such as "review bomb", "controversy", "free weekend", "price", "outage", "sale".
3. Read the pages that seem to answer. A page must be about those days, not about the game in general.

**Rules:**

- The direction counts. A fall needs something players disliked, a rise something they liked.
- Start each note with `confirmed:` when a source ties players' reaction to the cause given, or `fits:` when the cause fits the days and the direction, no source says so, and nothing else was found. `fits:` is allowed for `update` and for `other`.
- For `other` and `both`, fill `other` with one code: `sale`, `free_days`, `new_price`, `free_to_play`, `awards_week` (Steam Awards nominations, late November), `after_awards` (the return to normal in the month after), `review_bomb` (a campaign about something outside the game's update), `close_update` (another update within a week), or `something_else` and say what in the note.
- `link`: the page that supports the answer best. Empty only for `cant_tell`.
- When in doubt between two answers, choose `cant_tell`. No share of any answer is expected.
- Never quote a player's review, and don't open individual reviews. Press articles and studio posts are the sources.
- Open no other file of the repository, and don't look for this project on the web.

**Output:** `cause-answers.csv` with the columns `id,answer,other,link,note`, one line per id of the list, UTF-8, notes of one sentence without line breaks, quoted when they hold a comma. Save after every five lines.
