import test from "node:test";
import assert from "node:assert/strict";

import { LITELLM_CHAT_PROVIDERS } from "@/lib/chat/scope";
import {
  parseSettingsProviderValue,
  parseSettingsReasoningEffortValue,
} from "./settings-values";

test("settings parsers accept supported values", () => {
  for (const value of ["", ...LITELLM_CHAT_PROVIDERS] as const) {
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
