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

import { mutationKeys, queryKeys } from "@/lib/query-keys";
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
  };
}

function vectorEmbeddingStatus(device: "cpu" | "gpu" = "gpu") {
  return {
    active: { device: "gpu" as const },
    configured: { device },
  };
}

function externalSourceSettings() {
  const timestamp = "2026-08-14T12:00:00Z";
  return [
    {
      source: "nlab" as const,
      enabled: true,
      preference_version: 1,
      created_at: timestamp,
      updated_at: timestamp,
    },
    {
      source: "stacks" as const,
      enabled: true,
      preference_version: 1,
      created_at: timestamp,
      updated_at: timestamp,
    },
    {
      source: "arxiv" as const,
      enabled: true,
      preference_version: 1,
      created_at: timestamp,
      updated_at: timestamp,
    },
    {
      source: "wikipedia" as const,
      enabled: false,
      preference_version: 1,
      created_at: timestamp,
      updated_at: timestamp,
    },
  ];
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

test("settings dialog uses backend-owned LLM routes and keeps only chunk size locally", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = createQueryClient();
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
    useSettingsStore.getState().reset();
    window.localStorage.clear();
  });

  useSettingsStore.getState().reset();
  useSettingsStore.getState().setExtractionSettings({
    extractionChunkLimit: 12000,
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (request.url.endsWith("/settings/external-sources"))
      return Response.json(externalSourceSettings());
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([
        {
          id: "64e45779-c1f7-5c6a-a2c0-124576870002",
          slug: "openai",
          display_name: "OpenAI",
          adapter_family: "openai",
          default_base_url: "https://api.openai.com/v1",
          discovery_capability: "remote",
          enabled: true,
        },
      ]);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json(
        ["agent_chat", "statement_extraction", "subagent_default"].map(
          (taskKind) => ({
            taskKind,
            source: "unconfigured",
            configured: false,
            available: false,
            route: null,
            providerDisplayName: null,
            modelDisplayName: null,
            remoteModelId: null,
            reasoningEffort: null,
          }),
        ),
      );
    }
    if (request.url.endsWith("/connection")) return Response.json(null);
    throw new Error(`Unexpected settings request: ${request.url}`);
  };
  const user = userEvent.setup();
  const view = renderDialog(client);

  await user.click(view.getByRole("button", { name: "Settings" }));
  assert.ok(view.getByRole("heading", { name: "Configuration" }));
  const languageTab = view.getByRole("tab", { name: "Language models" });
  const ocrTab = view.getByRole("tab", { name: "OCR service" });
  const vectorEmbeddingTab = view.getByRole("tab", {
    name: "Vector embeddings",
  });
  const externalSourcesTab = view.getByRole("tab", {
    name: "External sources",
  });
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

  assert.ok(within(languagePanel).getByRole("tab", { name: "Task routes" }));
  await waitFor(() => {
    assert.ok(within(languagePanel).getByLabelText("Chat agent"));
    assert.ok(within(languagePanel).getByLabelText("Statement extraction"));
  });
  const chunkLimit = within(languagePanel).getByLabelText(
    "Extraction chunk-size override",
  ) as HTMLInputElement;
  assert.equal(chunkLimit.value, "12000");
  await user.clear(chunkLimit);
  await user.type(chunkLimit, "9000");
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);

  await user.click(
    within(languagePanel).getByRole("tab", { name: "Connections" }),
  );
  await waitFor(() => {
    assert.ok(within(languagePanel).getByLabelText("API key"));
    assert.ok(within(languagePanel).getByText("Not connected."));
  });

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
  ocrTab.focus();
  await user.keyboard("{ArrowDown}");
  await waitFor(() => {
    assert.equal(vectorEmbeddingTab.matches(":focus"), true);
    assert.equal(vectorEmbeddingTab.getAttribute("aria-selected"), "true");
  });
  assert.ok(view.getByText("Vector-embedding processor"));
  vectorEmbeddingTab.focus();
  await user.keyboard("{ArrowDown}");
  await waitFor(() => {
    assert.equal(externalSourcesTab.matches(":focus"), true);
    assert.equal(externalSourcesTab.getAttribute("aria-selected"), "true");
  });
  assert.ok(view.getByRole("heading", { name: "External sources" }));

  await user.click(view.getByRole("button", { name: "Close" }));
  await user.click(view.getByRole("button", { name: "Settings" }));
  const reopenedLanguageTab = view.getByRole("tab", {
    name: "Language models",
  });
  assert.equal(reopenedLanguageTab.getAttribute("aria-selected"), "true");
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);
  await user.click(view.getByRole("button", { name: "Close" }));
});

test("manual connections use manual models without remote refresh", async (t) => {
  const client = createQueryClient();
  const composerCatalogKey = queryKeys.llmChatModelCatalog(apiUrl);
  client.setQueryData(composerCatalogKey, {
    defaultOptionKey: null,
    options: [],
  });
  const originalFetch = globalThis.fetch;
  const requests: Array<{ method: string; url: string; body?: unknown }> = [];
  const providers = [
    {
      id: "provider-compatible",
      slug: "openai-compatible",
      display_name: "Compatible server",
      adapter_family: "openai",
      default_base_url: null,
      discovery_capability: "manual",
      enabled: true,
    },
    {
      id: "provider-openai",
      slug: "openai",
      display_name: "OpenAI",
      adapter_family: "openai",
      default_base_url: "https://api.openai.com/v1",
      discovery_capability: "remote",
      enabled: true,
    },
  ];
  const connections = {
    "provider-compatible": {
      provider_id: "provider-compatible",
      base_url_override: "http://localhost:8000/v1",
      authentication_kind: "api_key",
      enabled: true,
      configured: true,
    },
    "provider-openai": {
      provider_id: "provider-openai",
      base_url_override: null,
      authentication_kind: "api_key",
      enabled: true,
      configured: true,
    },
  } as const;
  const manualModel = {
    id: "model-compatible",
    provider_id: "provider-compatible",
    remote_model_id: "local/model-v1",
    display_name: "Local model",
    capability_hints: {},
    reasoning_control: null,
    context_limit: null,
    output_limit: null,
    discovery_source: "manual",
    discovered_at: null,
    enabled: true,
    available: true,
  };
  const discoveredModel = {
    ...manualModel,
    id: "model-discovered",
    remote_model_id: "discovered/model-v2",
    display_name: "Discovered model",
    discovery_source: "remote",
    discovered_at: "2026-08-13T12:00:00Z",
  };

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const recorded: { method: string; url: string; body?: unknown } = {
      method: request.method,
      url: request.url,
    };
    if (request.method !== "GET" && request.method !== "DELETE") {
      const bodyText = await request.clone().text();
      if (bodyText) recorded.body = JSON.parse(bodyText) as unknown;
    }
    requests.push(recorded);

    if (request.url.endsWith("/settings/ocr")) {
      return Response.json(glmStatus());
    }
    if (request.url.endsWith("/settings/vector-embeddings")) {
      return Response.json(vectorEmbeddingStatus());
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    if (request.url.endsWith("/llm/providers")) {
      return Response.json(providers);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json(
        ["agent_chat", "statement_extraction", "subagent_default"].map(
          (taskKind) => ({
            taskKind,
            source: "unconfigured",
            configured: false,
            available: false,
            route: null,
            providerDisplayName: null,
            modelDisplayName: null,
            remoteModelId: null,
            reasoningEffort: null,
          }),
        ),
      );
    }
    if (request.url.endsWith("/models/refresh")) {
      return Response.json({
        provider_id: "provider-compatible",
        models: [manualModel],
      });
    }
    if (
      request.method === "PATCH" &&
      request.url.endsWith("/models/model-compatible")
    ) {
      return Response.json({
        ...manualModel,
        display_name: "Readable local model",
      });
    }
    if (request.url.endsWith("/models")) {
      if (request.method === "POST") {
        return Response.json(
          {
            ...manualModel,
            id: "model-added",
            remote_model_id: "local/new-model",
            display_name: "New local model",
          },
          { status: 201 },
        );
      }
      const compatible = request.url.includes("provider-compatible");
      return Response.json({
        provider_id: compatible ? "provider-compatible" : "provider-openai",
        models: compatible ? [manualModel, discoveredModel] : [],
      });
    }
    if (request.url.endsWith("/connection")) {
      const providerId = request.url.includes("provider-compatible")
        ? "provider-compatible"
        : "provider-openai";
      if (request.method === "PUT") {
        return Response.json(connections[providerId]);
      }
      return Response.json(connections[providerId]);
    }
    throw new Error(
      `Unexpected settings request: ${request.method} ${request.url}`,
    );
  };
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Connections" }));

  await view.findByLabelText("Remote model ID");
  assert.equal(
    view.queryByLabelText("Friendly name for discovered/model-v2"),
    null,
  );
  assert.equal(view.queryByRole("button", { name: "Refresh" }), null);
  assert.ok(
    view.getByText(/does not expose \/models, add its exact model ID here/),
  );
  assert.equal(
    (view.getByLabelText("API URL") as HTMLInputElement).value,
    "http://localhost:8000/v1",
  );

  await user.type(view.getByLabelText("API key"), "write-only");
  await user.clear(view.getByLabelText("API URL"));
  await user.type(view.getByLabelText("API URL"), "http://localhost:9000/v1");
  await user.click(view.getByRole("button", { name: "Replace connection" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url }) =>
          method === "PUT" && url.endsWith("provider-compatible/connection"),
      ),
    );
    assert.equal(client.getQueryState(composerCatalogKey)?.isInvalidated, true);
  });
  assert.equal(
    requests.some(
      ({ method, url }) => method === "POST" && url.endsWith("models/refresh"),
    ),
    false,
  );

  await user.type(view.getByLabelText("Remote model ID"), "local/new-model");
  await user.type(
    view.getByLabelText("Friendly name (optional)"),
    "New local model",
  );
  await user.click(view.getByRole("button", { name: "Add model" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url, body }) =>
          method === "POST" &&
          url.endsWith("provider-compatible/models") &&
          JSON.stringify(body) ===
            JSON.stringify({
              remote_model_id: "local/new-model",
              display_name: "New local model",
            }),
      ),
    );
  });

  const modelName = view.getByLabelText("Friendly name for local/model-v1");
  await user.clear(modelName);
  await user.type(modelName, "Readable local model");
  await user.click(view.getByRole("button", { name: "Save local/model-v1" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url, body }) =>
          method === "PATCH" &&
          url.endsWith("models/model-compatible") &&
          JSON.stringify(body) ===
            JSON.stringify({ display_name: "Readable local model" }),
      ),
    );
  });

  await user.selectOptions(view.getByLabelText("Provider"), "provider-openai");
  assert.ok(await view.findByRole("button", { name: "Refresh" }));
  assert.equal(view.queryByLabelText("Remote model ID"), null);
  assert.equal(
    (view.getByLabelText("API URL") as HTMLInputElement).value,
    "https://api.openai.com/v1",
  );

  await user.clear(view.getByLabelText("API URL"));
  await user.type(
    view.getByLabelText("API URL"),
    "https://openai-proxy.example/v1",
  );
  await user.click(view.getByRole("button", { name: "Save API URL" }));
  await waitFor(() => {
    const openaiPut = requests.find(
      ({ method, url }) =>
        method === "PATCH" && url.endsWith("provider-openai/connection"),
    );
    assert.deepEqual(openaiPut?.body, {
      base_url_override: "https://openai-proxy.example/v1",
    });
  });
  assert.equal(
    requests.some(
      ({ method, url }) => method === "POST" && url.endsWith("models/refresh"),
    ),
    false,
  );
});

test("pending OCR save rejects every dialog dismissal and keeps a failure visible", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      if (request.url.endsWith("/settings/external-sources")) {
        return Response.json(externalSourceSettings());
      }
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
    if (request.method === "GET") {
      return request.url.endsWith("/settings/external-sources")
        ? Response.json(externalSourceSettings())
        : Response.json(glmStatus());
    }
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
  const closeButton = view.getByRole("button", { name: "Close" });
  await user.click(closeButton);
  assert.ok(view.getByRole("button", { name: "Saving…" }));

  pendingPut.resolve(
    Response.json({
      ...glmStatus(),
      configured: { provider: "mineru", mineru_executable: null },
    }),
  );
  await view.findByText(/Please restart the app/);
  assert.ok(view.getByRole("button", { name: "Save OCR settings" }));

  await user.click(closeButton);
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });
});

test("external source mutation stays pending across settings tab navigation", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return request.url.endsWith("/settings/external-sources")
        ? Response.json(externalSourceSettings())
        : Response.json(glmStatus());
    }
    if (request.url.endsWith("/settings/external-sources/nlab")) {
      putCount += 1;
      return pendingPut.promise;
    }
    throw new Error(`Unexpected settings request: ${request.url}`);
  };
  t.after(() => {
    pendingPut.resolve(Response.json(externalSourceSettings()[0]));
    client.clear();
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "External sources" }));
  const nlab = await view.findByRole("switch", { name: /^nLab/ });
  await user.click(nlab);
  await waitFor(() => assert.equal(putCount, 1));
  assert.equal((nlab as HTMLButtonElement).disabled, true);

  await user.click(view.getByRole("tab", { name: "OCR service" }));
  await user.click(view.getByRole("tab", { name: "External sources" }));
  const pendingNlab = view.getByRole("switch", { name: /^nLab/ });
  assert.equal((pendingNlab as HTMLButtonElement).disabled, true);
  await user.click(pendingNlab);
  assert.equal(putCount, 1);

  await user.click(view.getByRole("button", { name: "Close" }));
  assert.ok(view.getByRole("dialog"));

  pendingPut.resolve(
    Response.json(
      {
        error: {
          code: "external_source_settings_error",
          message: "Could not save nLab.",
          request_id: "request-write",
        },
      },
      { status: 500 },
    ),
  );
  assert.equal(
    (await view.findByRole("alert")).textContent,
    "Could not save nLab.",
  );
  assert.equal(pendingNlab.getAttribute("aria-checked"), "true");
  await user.click(view.getByRole("button", { name: "Close" }));
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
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
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return request.url.endsWith("/settings/external-sources")
      ? Response.json(externalSourceSettings())
      : Response.json(glmStatus());
  };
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
