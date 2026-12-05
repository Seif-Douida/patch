import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { AlertRule } from "@/lib/types";

import { AlertRulesTable } from "./AlertRulesTable";

afterEach(cleanup);

const RULES: AlertRule[] = [
  {
    id: "data_stale",
    title: "data stale",
    label: "alert",
    threshold: 60,
    meaning: "The newest data is more than 60 hours old.",
  },
  {
    id: "api_down",
    title: "pp-api down",
    label: "alert",
    threshold: 2,
    meaning: "Two health checks in a row failed.",
  },
];

describe("AlertRulesTable", () => {
  it("the_rules_table_reads_plainly", () => {
    render(<AlertRulesTable rules={RULES} />);

    expect(screen.getByText("Show the alert rules")).toBeTruthy();
    const headers = screen.getAllByRole("columnheader").map((cell) => cell.textContent);
    expect(headers).toEqual(["Alert", "Opens when", "Technically"]);
    const row = screen.getByRole("row", { name: /^data stale/ });
    expect(within(row).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      "data stale",
      "The published data is more than 60 hours old.",
      "The newest data is more than 60 hours old.",
    ]);
  });
});
