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

  assert.deepEqual(migrated, {
    extractionChunkLimit: 12000,
    extractionConcurrency: undefined,
  });
});

test("settings migration rejects invalid chunk limits", () => {
  assert.deepEqual(migrateSettingsState({ extractionChunkLimit: 0 }), {
    extractionChunkLimit: undefined,
    extractionConcurrency: undefined,
  });
});

test("concurrency updates preserve chunk size and reject invalid persisted values", () => {
  const store = useSettingsStore.getState();
  store.reset();
  store.setExtractionSettings({ extractionChunkLimit: 12000 });
  store.setExtractionSettings({ extractionConcurrency: 4 });
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 12000);
  assert.equal(useSettingsStore.getState().extractionConcurrency, 4);
  store.setExtractionSettings({ extractionChunkLimit: 9000 });
  assert.equal(useSettingsStore.getState().extractionConcurrency, 4);
  assert.deepEqual(migrateSettingsState(useSettingsStore.getState()), {
    extractionChunkLimit: 9000,
    extractionConcurrency: 4,
  });

  for (const value of [0, -1, 1.5, NaN, Infinity, "4", true]) {
    const migrated = migrateSettingsState({
      extractionConcurrency: value,
    }) as Record<string, unknown>;
    assert.equal(migrated.extractionConcurrency, undefined);
  }
  store.setExtractionSettings({ extractionConcurrency: undefined });
  assert.equal(useSettingsStore.getState().extractionConcurrency, undefined);
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);
  store.reset();
});
