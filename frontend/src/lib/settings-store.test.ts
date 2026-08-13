import assert from "node:assert/strict";
import test from "node:test";

import { migrateSettingsState, useSettingsStore } from "./settings-store";

test("settings store starts with no extraction override intent", () => {
  assert.equal(useSettingsStore.getState().extractionChunkLimit, undefined);
});

test("settings store canonicalizes invalid chunk limits", () => {
  useSettingsStore.getState().setExtractionSettings({
    extractionChunkLimit: 0,
  });
  assert.equal(useSettingsStore.getState().extractionChunkLimit, undefined);

  useSettingsStore.getState().setExtractionSettings({
    extractionChunkLimit: 12000,
  });
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 12000);
});

test("settings migration removes every legacy credential and route field", () => {
  const migrated = migrateSettingsState({
    agentApiKey: "agent-secret",
    agentBaseUrl: "https://agent.test/v1",
    agentModel: "agent-model",
    agentProvider: "openai",
    agentReasoningEffort: "high",
    extractionApiKey: "extraction-secret",
    extractionBaseUrl: "https://extraction.test/v1",
    extractionChunkLimit: 12000,
    extractionModel: "extraction-model",
    extractionProvider: "openrouter",
    extractionReasoningEffort: "medium",
  }) as Record<string, unknown>;

  assert.deepEqual(migrated, { extractionChunkLimit: 12000 });
  assert.equal(JSON.stringify(migrated).includes("secret"), false);
});

test("settings migration rejects invalid chunk limits", () => {
  assert.deepEqual(migrateSettingsState({ extractionChunkLimit: 0 }), {
    extractionChunkLimit: undefined,
  });
});
