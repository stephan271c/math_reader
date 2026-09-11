import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import type { ExtractionPipelineSettings } from "@/lib/api/backend";
import { useSettingsStore } from "@/lib/settings-store";
import { useExtractionSettings } from "./use-extraction-settings";

beforeEach(() => {
  window.localStorage.clear();
  act(() => useSettingsStore.getState().reset());
});

test("useExtractionSettings exposes browser-owned extraction overrides", () => {
  let latestSettings: ExtractionPipelineSettings | undefined;

  function Harness() {
    latestSettings = useExtractionSettings();
    return null;
  }

  render(createElement(Harness));
  assert.deepEqual(latestSettings, {});

  act(() => {
    useSettingsStore.getState().setExtractionSettings({
      extractionChunkLimit: 9000,
    });
  });
  assert.deepEqual(latestSettings, { chunkLimit: 9000 });

  act(() => {
    useSettingsStore
      .getState()
      .setExtractionSettings({ extractionConcurrency: 4 });
  });
  assert.deepEqual(latestSettings, { chunkLimit: 9000, concurrency: 4 });

  act(() => {
    useSettingsStore.getState().setExtractionSettings({
      extractionChunkLimit: undefined,
      extractionConcurrency: undefined,
    });
  });
  assert.deepEqual(latestSettings, {});
});
