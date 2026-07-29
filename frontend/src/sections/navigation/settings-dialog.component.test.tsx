import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  fireEvent,
  render,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { mutationKeys } from "@/lib/query-keys";
import { useSettingsStore } from "@/lib/settings-store";
import { SettingsDialog } from "./settings-dialog";

const apiUrl = "http://settings-dialog.test";

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function glmStatus() {
  return {
    active: { provider: "glmocr" as const },
    configured: { provider: "glmocr" as const },
    restart_required: false,
  };
}

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
} {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function renderDialog(client: QueryClient, dialogApiUrl = apiUrl) {
  return render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(SettingsDialog, { apiUrl: dialogApiUrl }),
    ),
  );
}

test("settings dialog preserves LLM settings and uses stable vertical top-level tabs", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = createQueryClient();
  t.after(() => {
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
  globalThis.fetch = async () => Response.json(glmStatus());
  const user = userEvent.setup();
  const view = renderDialog(client);

  await user.click(view.getByRole("button", { name: "Settings" }));
  assert.ok(view.getByRole("heading", { name: "Configuration" }));
  assert.equal(
    view.queryByText(
      /Manage language-model connections and the application-wide OCR service/,
    ),
    null,
  );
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

  const agentApiKey = within(languagePanel).getByLabelText("API Key", {
    selector: "#agentApiKey",
  }) as HTMLInputElement;
  assert.ok(
    within(languagePanel).getByRole("tab", {
      name: "Chat Agent",
    }),
  );
  assert.equal(
    within(languagePanel).queryByRole("tab", {
      name: "Agent Pipeline",
    }),
    null,
  );
  assert.ok(
    within(languagePanel).getByRole("heading", {
      name: "Chat Agent Provider",
    }),
  );
  assert.equal(
    within(languagePanel).queryByText(
      "The LLM used for multi-step reasoning and deep answering.",
    ),
    null,
  );
  assert.equal(
    within(languagePanel).queryByRole("heading", { name: "Reasoning" }),
    null,
  );
  assert.equal(
    within(languagePanel).queryByText(
      /Optional controls for models and providers that expose reasoning parameters/,
    ),
    null,
  );
  assert.equal(agentApiKey.value, "agent-key");
  await user.clear(agentApiKey);
  await user.type(agentApiKey, "a");
  assert.equal(useSettingsStore.getState().agentApiKey, "a");

  await user.click(
    within(languagePanel).getByRole("tab", { name: "Extraction Pipeline" }),
  );
  assert.equal(
    within(languagePanel).queryByRole("heading", { name: "Reasoning" }),
    null,
  );
  assert.equal(
    within(languagePanel).queryByText(
      /Optional controls for models and providers that expose reasoning parameters/,
    ),
    null,
  );
  const extractionApiKey = within(languagePanel).getByLabelText("API Key", {
    selector: "#extractionApiKey",
  }) as HTMLInputElement;
  assert.equal(extractionApiKey.value, "extraction-key");
  assert.equal(
    (
      within(languagePanel).getByLabelText("Model Name", {
        selector: "#extractionModel",
      }) as HTMLInputElement
    ).value,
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
  assert.equal(view.queryByRole("heading", { name: "OCR service" }), null);
  assert.equal(
    view.queryByText(/Choose the application-wide OCR provider/),
    null,
  );

  await user.click(view.getByRole("button", { name: "Close" }));
  await user.click(view.getByRole("button", { name: "Settings" }));
  const reopenedLanguageTab = view.getByRole("tab", {
    name: "Language models",
  });
  assert.equal(reopenedLanguageTab.getAttribute("aria-selected"), "true");
  const reopenedLanguagePanelId =
    reopenedLanguageTab.getAttribute("aria-controls");
  assert.ok(reopenedLanguagePanelId);
  const reopenedLanguagePanel = document.getElementById(
    reopenedLanguagePanelId,
  );
  assert.ok(reopenedLanguagePanel);
  assert.equal(
    (
      within(reopenedLanguagePanel).getByLabelText("API Key", {
        selector: "#agentApiKey",
      }) as HTMLInputElement
    ).value,
    "a",
  );
  await user.click(
    within(reopenedLanguagePanel).getByRole("tab", {
      name: "Extraction Pipeline",
    }),
  );
  assert.equal(
    (
      within(reopenedLanguagePanel).getByLabelText("API Key", {
        selector: "#extractionApiKey",
      }) as HTMLInputElement
    ).value,
    "e",
  );
  await user.click(view.getByRole("button", { name: "Close" }));
});

test("pending OCR save rejects every dialog dismissal and keeps a failure visible", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(glmStatus());
    }
    putCount += 1;
    return pendingPut.promise;
  };
  t.after(() => {
    pendingPut.resolve(Response.json(glmStatus()));
    client.clear();
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "OCR service" }));
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await waitFor(() => assert.equal(putCount, 1));

  const ocrPanelControl = view.getByRole("radio", { name: /^MinerU/ });
  const closeButton = view.getByRole("button", { name: "Close" });
  await user.click(closeButton);
  assert.equal(ocrPanelControl.isConnected, true);

  await user.keyboard("{Escape}");
  assert.equal(ocrPanelControl.isConnected, true);

  fireEvent.pointerDown(document.body, {
    button: 0,
    pointerType: "mouse",
  });
  fireEvent.click(document.body);
  assert.equal(ocrPanelControl.isConnected, true);

  const settingsTrigger = view.getByRole("button", {
    hidden: true,
    name: "Settings",
  });
  fireEvent.click(settingsTrigger);
  fireEvent.click(view.getByRole("button", { name: "Saving…" }));
  assert.equal(putCount, 1);
  assert.equal(ocrPanelControl.isConnected, true);

  pendingPut.resolve(
    Response.json(
      {
        error: {
          code: "ocr_configuration_error",
          message: "Could not write OCR configuration.",
          request_id: "request-write",
        },
      },
      { status: 500 },
    ),
  );
  assert.equal(
    (await view.findByRole("alert")).textContent,
    "Could not write OCR configuration.",
  );

  await user.click(closeButton);
  await waitFor(() => assert.equal(ocrPanelControl.isConnected, false));
});

test("successful pending OCR save remains visible and closing resumes after settlement", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return request.method === "GET"
      ? Response.json(glmStatus())
      : pendingPut.promise;
  };
  t.after(() => {
    pendingPut.resolve(Response.json(glmStatus()));
    client.clear();
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "OCR service" }));
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  const closeButton = view.getByRole("button", { name: "Close" });
  await user.click(closeButton);
  assert.ok(view.getByRole("button", { name: "Saving…" }));

  pendingPut.resolve(
    Response.json({
      ...glmStatus(),
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: true,
    }),
  );
  await view.findByText(/Please restart the app/);
  assert.ok(view.getByRole("button", { name: "Save OCR settings" }));

  await user.click(closeButton);
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });
});

test("a pending OCR save for another API URL does not block ordinary close", async (t) => {
  const client = createQueryClient();
  const pendingOtherSave = deferred<void>();
  const otherMutation = client.getMutationCache().build(client, {
    mutationFn: () => pendingOtherSave.promise,
    mutationKey: mutationKeys.ocrSettings("http://other-backend.test"),
  });
  const otherExecution = otherMutation.execute(undefined);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => Response.json(glmStatus());
  t.after(async () => {
    pendingOtherSave.resolve();
    await otherExecution;
    client.clear();
    globalThis.fetch = originalFetch;
  });

  await waitFor(() => assert.equal(client.isMutating(), 1));
  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  assert.ok(view.getByRole("dialog"));

  await user.click(view.getByRole("button", { name: "Close" }));
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));

  await act(async () => {
    pendingOtherSave.resolve();
    await otherExecution;
  });
});
