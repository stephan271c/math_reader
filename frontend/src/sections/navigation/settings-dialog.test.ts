import test from "node:test";
import assert from "node:assert/strict";

import {
  parseSettingsProviderValue,
  parseSettingsReasoningEffortValue,
} from "./settings-dialog";

test("settings parsers accept supported values", () => {
  for (const value of ["", "openai", "openrouter"] as const) {
    assert.equal(parseSettingsProviderValue(value), value);
  }

  for (const value of [
    "",
    "default",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
  ] as const) {
    assert.equal(parseSettingsReasoningEffortValue(value), value);
  }
});

test("settings parsers ignore invalid values", () => {
  assert.equal(parseSettingsProviderValue("not-a-provider"), null);
  assert.equal(parseSettingsReasoningEffortValue("maximum"), null);
});
