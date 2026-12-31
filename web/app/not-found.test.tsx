import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import NotFound from "./not-found";

describe("NotFound", () => {
  afterEach(cleanup);

  it("looks_like_the_other_pages_and_leads_to_the_games", () => {
    const { container } = render(<NotFound />);
    expect(container.querySelector(".answer-page .answer h1")?.textContent).toBe(
      "This page isn't here",
    );
    expect(screen.getByRole("link", { name: "See all games" }).getAttribute("href")).toBe("/");
  });
});
