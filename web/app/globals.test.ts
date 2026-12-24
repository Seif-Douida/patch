import { existsSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const css = readFileSync(path.join(__dirname, "globals.css"), "utf8");
const [light = "", dark = ""] = css.split("prefers-color-scheme: dark");

function token(theme: string, name: string): string {
  const value = new RegExp(`--${name}:\\s*(#[0-9a-f]{6})`).exec(theme)?.[1];
  if (value === undefined) throw new Error(`--${name} isn't a plain colour`);
  return value;
}

function luminance(hex: string): number {
  const [r = 0, g = 0, b = 0] = [1, 3, 5].map((at) => {
    const c = parseInt(hex.slice(at, at + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [high = 0, low = 0] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (high + 0.05) / (low + 0.05);
}

// WCAG AA for text of ordinary size.
describe.each([
  ["light", light],
  ["dark", dark],
])("%s colours", (_, theme) => {
  it.each(["ink", "ink-2", "ink-3"])("--%s reads on every background", (ink) => {
    for (const background of ["page", "surface", "chip"]) {
      expect(contrast(token(theme, ink), token(theme, background))).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("the_ask_button_s_white_label_reads", () => {
    expect(contrast("#ffffff", token(theme, "action"))).toBeGreaterThanOrEqual(4.5);
  });
});

it("an_unknown_address_shows_the_site_s_own_page", () => {
  // Without this file Azure answers with its own 404 page. Next writes ours to 404.html.
  const config = JSON.parse(
    readFileSync(path.join(__dirname, "../public/staticwebapp.config.json"), "utf8"),
  ) as { responseOverrides: Record<string, unknown> };
  expect(config.responseOverrides["404"]).toEqual({ rewrite: "/404.html" });
  expect(existsSync(path.join(__dirname, "not-found.tsx"))).toBe(true);
});
