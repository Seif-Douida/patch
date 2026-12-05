"use client";

import { useSyncExternalStore } from "react";

import { type DataInputs, dataAnswer, type Status } from "@/lib/answers";

import { StatusChip } from "./CheckSummary";

const noUpdates = () => () => {};

/** False while the server renders and while the browser hydrates, true after. */
function useHydrated(): boolean {
  return useSyncExternalStore(
    noUpdates,
    () => true,
    () => false,
  );
}

/**
 * The data's freshness needs the visitor's clock (design M3): the build renders the answer from
 * the open issues alone, and once hydrated the browser compares the clock and swaps in "No" if
 * the data is too old. Hydrating with the build's answer keeps the markup matching.
 */
export function useDataAnswer(inputs: DataInputs): Status {
  return dataAnswer(inputs, useHydrated() ? new Date() : null);
}

export function DataChip({ inputs }: { inputs: DataInputs }) {
  return <StatusChip answer={useDataAnswer(inputs).answer} />;
}

export function DataLine({ inputs }: { inputs: DataInputs }) {
  return <>{useDataAnswer(inputs).line}</>;
}
