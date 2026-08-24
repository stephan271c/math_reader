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

test("settings migration preserves the current extraction chunk limit", () => {
  const migrated = migrateSettingsState({
    extractionChunkLimit: 12000,
    apiKey: "secret sentinel",
  }) as Record<string, unknown>;

  assert.deepEqual(migrated, { extractionChunkLimit: 12000 });
});

test("settings migration rejects invalid chunk limits", () => {
  assert.deepEqual(migrateSettingsState({ extractionChunkLimit: 0 }), {
    extractionChunkLimit: undefined,
  });
});
