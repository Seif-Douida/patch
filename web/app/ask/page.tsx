import type { Metadata } from "next";

import { AskForm } from "@/components/AskForm";
import { askableGames } from "@/lib/ask";
import { loadIndex } from "@/lib/data";

export const metadata: Metadata = {
  title: "Ask",
  description: "Ask what changed in a game's Steam reviews. Every answer is checked against the data.",
};

/**
 * Ask (Phase 5, design D11). The page is static: the games come from the index at build time and
 * the API's address from NEXT_PUBLIC_API_URL (publish-site.yml reads pp-api's); the form asks the
 * API from the browser.
 */
export default function AskPage() {
  const index = loadIndex();
  return (
    <div className="answer-page ask-page">
      <header className="answer">
        <h1>
          <span className="answer-subject">Ask</span> What changed in a game&apos;s reviews?
        </h1>
        <p className="answer-line">
          Pick a game and ask what changed, and when. The answer follows the same rules as our
          reports: every sentence is checked against the data, and none names a cause.
        </p>
      </header>
      <AskForm
        games={askableGames(index)}
        apiUrl={process.env.NEXT_PUBLIC_API_URL ?? null}
        model={index.aspect_model}
      />
    </div>
  );
}
