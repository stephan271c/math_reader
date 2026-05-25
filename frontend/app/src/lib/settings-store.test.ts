import test from "node:test";
import assert from "node:assert/strict";

import { migrateSettingsState } from "./settings-store";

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
});
