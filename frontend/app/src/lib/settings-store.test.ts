import test from "node:test";
import assert from "node:assert/strict";

import {
  DEFAULT_EXTRACTION_CHUNK_LIMIT,
  migrateSettingsState,
  useSettingsStore,
} from "./settings-store";

test("settings store defaults extraction chunk limit", () => {
  assert.equal(
    useSettingsStore.getState().extractionChunkLimit,
    DEFAULT_EXTRACTION_CHUNK_LIMIT,
  );
  assert.equal(useSettingsStore.getState().extractionReasoningEffort, "");
});

test("settings migration defaults old complete extraction settings to openai", () => {
  const migrated = migrateSettingsState(
    {
      agentApiKey: "",
      agentModel: "",
      agentProvider: "",
      agentBaseUrl: "",
      agentReasoningEffort: "",
      extractionApiKey: "frontend-key",
      extractionModel: "openrouter/owl-alpha",
      extractionBaseUrl: "https://openrouter.ai/api/v1",
    },
    0,
  );

  assert.equal(
    (migrated as { extractionProvider?: string }).extractionProvider,
    "openai",
  );
  assert.equal(
    (migrated as { extractionChunkLimit?: number }).extractionChunkLimit,
    DEFAULT_EXTRACTION_CHUNK_LIMIT,
  );
  assert.equal(
    (migrated as { extractionReasoningEffort?: string })
      .extractionReasoningEffort,
    "",
  );
});

test("settings migration keeps blank extraction provider for incomplete settings", () => {
  const migrated = migrateSettingsState(
    {
      extractionApiKey: "frontend-key",
      extractionModel: "",
      extractionBaseUrl: "https://openrouter.ai/api/v1",
    },
    0,
  );

  assert.equal(
    (migrated as { extractionProvider?: string }).extractionProvider,
    undefined,
  );
  assert.equal(
    (migrated as { extractionChunkLimit?: number }).extractionChunkLimit,
    DEFAULT_EXTRACTION_CHUNK_LIMIT,
  );
  assert.equal(
    (migrated as { extractionReasoningEffort?: string })
      .extractionReasoningEffort,
    "",
  );
});

test("settings migration adds extraction reasoning effort for version 2 settings", () => {
  const migrated = migrateSettingsState(
    {
      extractionApiKey: "frontend-key",
      extractionModel: "openrouter/owl-alpha",
      extractionProvider: "openrouter",
      extractionBaseUrl: "https://openrouter.ai/api/v1",
      extractionChunkLimit: 30000,
    },
    2,
  );

  assert.equal(
    (migrated as { extractionReasoningEffort?: string })
      .extractionReasoningEffort,
    "",
  );
});

test("settings migration adds extraction chunk limit for version 1 settings", () => {
  const migrated = migrateSettingsState(
    {
      extractionApiKey: "frontend-key",
      extractionModel: "openrouter/owl-alpha",
      extractionProvider: "openrouter",
      extractionBaseUrl: "https://openrouter.ai/api/v1",
    },
    1,
  );

  assert.equal(
    (migrated as { extractionChunkLimit?: number }).extractionChunkLimit,
    DEFAULT_EXTRACTION_CHUNK_LIMIT,
  );
});
