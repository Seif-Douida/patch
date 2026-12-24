import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { LevelBar } from "./LevelBar";

describe("LevelBar", () => {
  afterEach(cleanup);

  it("the_bar_is_now_and_the_line_is_usual", () => {
    const { container } = render(<LevelBar now={45} usual={77} />);
    const fill = container.querySelector<HTMLElement>(".level-bar-now");
    const line = container.querySelector<HTMLElement>(".level-bar-usual");
    expect(fill?.style.width).toBe("45%");
    expect(line?.style.left).toBe("77%");
    // The numbers stand beside it as text, so a screen reader skips the drawing.
    expect(container.querySelector(".level-bar")?.getAttribute("aria-hidden")).toBe("true");
  });

  it("without_a_usual_level_there_is_no_line", () => {
    const { container } = render(<LevelBar now={45} usual={null} tone="negative" />);
    expect(container.querySelector(".level-bar-usual")).toBeNull();
    expect(container.querySelector(".level-bar-negative")).not.toBeNull();
  });
});
