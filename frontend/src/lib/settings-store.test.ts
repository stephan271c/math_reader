import assert from "node:assert/strict";
import test from "node:test";

import {
  normalizePersistedSettingsState,
  useSettingsStore,
} from "./settings-store";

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

test("persisted settings normalization preserves the current extraction chunk limit", () => {
  const normalized = normalizePersistedSettingsState({
    extractionChunkLimit: 12000,
    apiKey: "secret sentinel",
  });

  assert.deepEqual(normalized, {
    extractionChunkLimit: 12000,
    extractionConcurrency: undefined,
  });
});

test("persisted settings normalization rejects invalid chunk limits", () => {
  assert.deepEqual(normalizePersistedSettingsState({ extractionChunkLimit: 0 }), {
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
  assert.deepEqual(normalizePersistedSettingsState(useSettingsStore.getState()), {
    extractionChunkLimit: 9000,
    extractionConcurrency: 4,
  });

  for (const value of [0, -1, 1.5, NaN, Infinity, "4", true]) {
    const normalized = normalizePersistedSettingsState({
      extractionConcurrency: value,
    });
    assert.equal(normalized.extractionConcurrency, undefined);
  }
  store.setExtractionSettings({ extractionConcurrency: undefined });
  assert.equal(useSettingsStore.getState().extractionConcurrency, undefined);
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);
  store.reset();
});
