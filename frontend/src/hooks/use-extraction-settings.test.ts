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
  act(() => {
    useSettingsStore.getState().reset();
  });
});

test("useExtractionSettings ignores unrelated settings updates", () => {
  let renderCount = 0;
  let latestSettings: ExtractionPipelineSettings | undefined;

  function Harness() {
    renderCount += 1;
    latestSettings = useExtractionSettings();
    return null;
  }

  render(createElement(Harness));

  assert.equal(renderCount, 1);
  assert.deepEqual(latestSettings, {});

  act(() => {
    useSettingsStore.getState().setAgentSettings({
      agentModel: "unrelated-agent-model",
    });
  });

  assert.equal(renderCount, 1);

  act(() => {
    useSettingsStore.getState().setExtractionSettings({
      extractionApiKey: "frontend-key",
      extractionModel: "openrouter/owl-alpha",
      extractionProvider: "openrouter",
      extractionBaseUrl: "https://openrouter.ai/api/v1",
      extractionChunkLimit: 12000,
      extractionReasoningEffort: "high",
    });
  });

  assert.equal(renderCount, 2);
  assert.deepEqual(latestSettings, {
    apiKey: "frontend-key",
    model: "openrouter/owl-alpha",
    provider: "openrouter",
    baseUrl: "https://openrouter.ai/api/v1",
    chunkLimit: 12000,
    reasoningEffort: "high",
  });
});

test("useExtractionSettings exposes only explicit override intent", () => {
  let latestSettings: ExtractionPipelineSettings | undefined;

  function Harness() {
    latestSettings = useExtractionSettings();
    return null;
  }

  render(createElement(Harness));

  act(() => {
    useSettingsStore.getState().setExtractionSettings({
      extractionChunkLimit: 9000,
    });
  });
  assert.deepEqual(latestSettings, { chunkLimit: 9000 });

  act(() => {
    useSettingsStore.getState().setExtractionSettings({
      extractionChunkLimit: undefined,
    });
  });
  assert.deepEqual(latestSettings, {});
});
