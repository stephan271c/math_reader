import test from "node:test";
import assert from "node:assert/strict";

import {
  parseSettingsProviderValue,
  parseSettingsReasoningEffortValue,
} from "./settings-dialog";

test("settings provider parser accepts blank and known providers", () => {
  assert.equal(parseSettingsProviderValue(""), "");
  assert.equal(parseSettingsProviderValue("openai"), "openai");
  assert.equal(parseSettingsProviderValue("openrouter"), "openrouter");
});

test("settings provider parser ignores invalid values", () => {
  assert.equal(parseSettingsProviderValue("not-a-provider"), null);
});

test("settings reasoning effort parser accepts blank and canonical values", () => {
  assert.equal(parseSettingsReasoningEffortValue(""), "");
  assert.equal(parseSettingsReasoningEffortValue("default"), "default");
  assert.equal(parseSettingsReasoningEffortValue("none"), "none");
  assert.equal(parseSettingsReasoningEffortValue("minimal"), "minimal");
  assert.equal(parseSettingsReasoningEffortValue("low"), "low");
  assert.equal(parseSettingsReasoningEffortValue("medium"), "medium");
  assert.equal(parseSettingsReasoningEffortValue("high"), "high");
  assert.equal(parseSettingsReasoningEffortValue("xhigh"), "xhigh");
});

test("settings reasoning effort parser ignores invalid values", () => {
  assert.equal(parseSettingsReasoningEffortValue("maximum"), null);
});
