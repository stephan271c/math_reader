import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { useSettingsStore } from "@/lib/settings-store";
import { SettingsDialog } from "./settings-dialog";

test("settings dialog preserves LLM settings and uses stable vertical top-level tabs", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  let view: ReturnType<typeof render> | undefined;
  t.after(() => {
    view?.unmount();
    client.clear();
    globalThis.fetch = originalFetch;
    useSettingsStore.getState().reset();
    window.localStorage.clear();
  });

  useSettingsStore.getState().reset();
  useSettingsStore.getState().setAgentSettings({
    agentApiKey: "agent-key",
    agentModel: "agent-model",
  });
  useSettingsStore.getState().setExtractionSettings({
    extractionApiKey: "extraction-key",
    extractionModel: "extraction-model",
  });
  globalThis.fetch = async () =>
    Response.json({
      active: { provider: "glmocr" },
      configured: { provider: "glmocr" },
      restart_required: false,
      active_mineru_runtime: null,
    });
  const user = userEvent.setup();
  view = render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(SettingsDialog, {
        apiUrl: "http://settings-dialog.test",
      }),
    ),
  );

  await user.click(view.getByRole("button", { name: "Settings" }));
  const languageTab = view.getByRole("tab", { name: "Language models" });
  const ocrTab = view.getByRole("tab", { name: "OCR service" });
  const languagePanelId = languageTab.getAttribute("aria-controls");
  assert.ok(languagePanelId);
  const languagePanel = document.getElementById(languagePanelId);
  assert.ok(languagePanel);
  assert.equal(languageTab.getAttribute("aria-selected"), "true");
  assert.equal(
    view
      .getByRole("tablist", { name: "Settings sections" })
      .getAttribute("aria-orientation"),
    "vertical",
  );

  const agentApiKey = within(languagePanel).getByLabelText(
    "API Key",
    { selector: "#agentApiKey" },
  ) as HTMLInputElement;
  assert.equal(agentApiKey.value, "agent-key");
  await user.clear(agentApiKey);
  await user.type(agentApiKey, "a");
  assert.equal(useSettingsStore.getState().agentApiKey, "a");

  await user.click(
    within(languagePanel).getByRole("tab", { name: "Extraction Pipeline" }),
  );
  const extractionApiKey = within(languagePanel).getByLabelText(
    "API Key",
    { selector: "#extractionApiKey" },
  ) as HTMLInputElement;
  assert.equal(extractionApiKey.value, "extraction-key");
  assert.equal(
    (within(languagePanel).getByLabelText("Model Name", {
      selector: "#extractionModel",
    }) as HTMLInputElement).value,
    "extraction-model",
  );
  await user.clear(extractionApiKey);
  await user.type(extractionApiKey, "e");
  assert.equal(useSettingsStore.getState().extractionApiKey, "e");

  languageTab.focus();
  await user.keyboard("{ArrowDown}");
  await waitFor(() => {
    assert.equal(ocrTab.matches(":focus"), true);
    assert.equal(ocrTab.getAttribute("aria-selected"), "true");
  });

  await user.click(view.getByRole("button", { name: "Close" }));
  await user.click(view.getByRole("button", { name: "Settings" }));
  const reopenedLanguageTab = view.getByRole("tab", {
    name: "Language models",
  });
  assert.equal(
    reopenedLanguageTab.getAttribute("aria-selected"),
    "true",
  );
  const reopenedLanguagePanelId = reopenedLanguageTab.getAttribute(
    "aria-controls",
  );
  assert.ok(reopenedLanguagePanelId);
  const reopenedLanguagePanel = document.getElementById(
    reopenedLanguagePanelId,
  );
  assert.ok(reopenedLanguagePanel);
  assert.equal(
    (within(reopenedLanguagePanel).getByLabelText(
      "API Key",
      { selector: "#agentApiKey" },
    ) as HTMLInputElement).value,
    "a",
  );
  await user.click(
    within(reopenedLanguagePanel).getByRole("tab", {
      name: "Extraction Pipeline",
    }),
  );
  assert.equal(
    (within(reopenedLanguagePanel).getByLabelText(
      "API Key",
      { selector: "#extractionApiKey" },
    ) as HTMLInputElement).value,
    "e",
  );
  await user.click(view.getByRole("button", { name: "Close" }));
});
