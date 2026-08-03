import assert from "node:assert/strict";
import test from "node:test";

import { migrateSettingsState, useSettingsStore } from "./settings-store";

test("settings store starts with no extraction override intent", () => {
  const state = useSettingsStore.getState();

  assert.equal(state.extractionApiKey, undefined);
  assert.equal(state.extractionBaseUrl, undefined);
  assert.equal(state.extractionChunkLimit, undefined);
  assert.equal(state.extractionModel, undefined);
  assert.equal(state.extractionProvider, undefined);
  assert.equal(state.extractionReasoningEffort, undefined);
});

test("settings store canonicalizes cleared extraction intent immediately", () => {
  useSettingsStore.getState().setExtractionSettings({
    extractionApiKey: "",
    extractionBaseUrl: " ",
    extractionChunkLimit: undefined,
    extractionModel: "",
    extractionProvider: "",
    extractionReasoningEffort: "",
  });
  const state = useSettingsStore.getState();

  assert.equal(state.extractionApiKey, undefined);
  assert.equal(state.extractionBaseUrl, undefined);
  assert.equal(state.extractionChunkLimit, undefined);
  assert.equal(state.extractionModel, undefined);
  assert.equal(state.extractionProvider, undefined);
  assert.equal(state.extractionReasoningEffort, undefined);
});

test("settings migration removes synthetic defaults without inferring a provider", () => {
  const migrated = migrateSettingsState(
    {
      extractionApiKey: "frontend-key",
      extractionBaseUrl: "https://models.test/v1",
      extractionChunkLimit: 30000,
      extractionModel: "extractor-model",
      extractionProvider: "",
      extractionReasoningEffort: "",
    },
    3,
  ) as Partial<ReturnType<typeof useSettingsStore.getState>>;

  assert.equal(migrated.extractionApiKey, "frontend-key");
  assert.equal(migrated.extractionBaseUrl, "https://models.test/v1");
  assert.equal(migrated.extractionChunkLimit, undefined);
  assert.equal(migrated.extractionModel, "extractor-model");
  assert.equal(migrated.extractionProvider, undefined);
  assert.equal(migrated.extractionReasoningEffort, undefined);
});

test("settings migration preserves real extraction override intent", () => {
  const migrated = migrateSettingsState(
    {
      extractionChunkLimit: 12000,
      extractionProvider: "openrouter",
      extractionReasoningEffort: "high",
    },
    3,
  ) as Partial<ReturnType<typeof useSettingsStore.getState>>;

  assert.equal(migrated.extractionChunkLimit, 12000);
  assert.equal(migrated.extractionProvider, "openrouter");
  assert.equal(migrated.extractionReasoningEffort, "high");
});

test("settings migration removes invalid and blank extraction overrides", () => {
  const migrated = migrateSettingsState(
    {
      extractionApiKey: " ",
      extractionChunkLimit: 0,
      extractionModel: "",
    },
    4,
  ) as Partial<ReturnType<typeof useSettingsStore.getState>>;

  assert.equal(migrated.extractionApiKey, undefined);
  assert.equal(migrated.extractionChunkLimit, undefined);
  assert.equal(migrated.extractionModel, undefined);
});
