import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { LazyDetails } from "./LazyDetails";

describe("LazyDetails", () => {
  afterEach(cleanup);

  it("draws_its_content_the_first_time_it_opens_and_keeps_it", () => {
    render(
      <LazyDetails summary="See it day by day">
        <p>The charts</p>
      </LazyDetails>,
    );
    expect(screen.queryByText("The charts")).toBeNull();

    const details = screen.getByText("See it day by day").closest("details");
    if (!details) throw new Error("no details element");
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(screen.getByText("The charts")).toBeTruthy();

    details.open = false;
    fireEvent(details, new Event("toggle"));
    expect(screen.getByText("The charts")).toBeTruthy(); // a chosen range survives closing it
  });
});
