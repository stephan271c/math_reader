import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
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
import { toast } from "sonner";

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

function extractionSettings(chunkLimit = 30_000) {
  return { chunk_limit: chunkLimit, concurrency: 3 };
}

function providerSummary(
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    slug: "openai",
    display_name: "OpenAI",
    default_base_url: "https://api.openai.com/v1",
    supports_manual_models: false,
    credential_fields: [
      { key: "api_key", label: "API key", required: true, secret: true },
    ],
    connected: false,
    connection_enabled: false,
    enabled_model_count: 0,
    catalog_model_count: 0,
    catalog_error: null,
    catalog_refresh_required: false,
    ...overrides,
  };
}

function catalogModel(overrides: Record<string, unknown> = {}) {
  return {
    api_protocol: "chat_completions",
    remote_model_id: "gpt-5",
    display_name: "GPT-5",
    editable: false,
    enabled: false,
    available: true,
    deprecated: false,
    max_output_tokens: null,
    input_cost_per_token: null,
    output_cost_per_token: null,
    cache_read_input_cost_per_token: null,
    cache_creation_input_cost_per_token: null,
    cost_unit: "usd_per_token",
    input_modalities: [],
    output_modalities: [],
    catalog_source: "litellm",
    catalog_revision: "test",
    reasoning_control: null,
    context: {
      status: "unavailable",
      provider_slug: "openai",
      remote_model_id: "gpt-5",
      reason: "unknown",
    },
    ...overrides,
  };
}

function catalog(models: unknown[], overrides: Record<string, unknown> = {}) {
  return {
    models,
    total: models.length,
    offset: 0,
    limit: 50,
    ...overrides,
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

async function waitForModelCatalogMutationSettlement(
  client: QueryClient,
): Promise<void> {
  if (client.isMutating({ mutationKey: mutationKeys.llmModelCatalog() }) === 0)
    return;
  await new Promise<void>((resolve) => {
    const unsubscribe = client.getMutationCache().subscribe(() => {
      if (
        client.isMutating({ mutationKey: mutationKeys.llmModelCatalog() }) === 0
      ) {
        unsubscribe();
        resolve();
      }
    });
  });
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

async function renderConnectionEditor(
  t: TestContext,
  handleConnection: (request: Request) => Promise<Response>,
  handleRefresh: (request: Request) => Promise<Response>,
) {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  const providers = [
    providerSummary({ connected: true, connection_enabled: true }),
    providerSummary({
      slug: "groq",
      display_name: "Groq",
      default_base_url: "https://api.groq.com/openai/v1",
      connected: true,
      connection_enabled: true,
    }),
  ];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const pathname = new URL(request.url).pathname;
    if (pathname.endsWith("/settings/extraction"))
      return Response.json(extractionSettings());
    if (pathname.endsWith("/settings/ocr")) return Response.json(glmStatus());
    if (pathname.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (pathname.endsWith("/settings/external-sources"))
      return Response.json(externalSourceSettings());
    if (pathname.endsWith("/llm/providers")) return Response.json(providers);
    if (pathname.endsWith("/llm/task-selections")) return Response.json([]);
    if (pathname.endsWith("/llm/route-options"))
      return Response.json({ models: [] });
    if (pathname.endsWith("/connection")) return handleConnection(request);
    if (pathname.endsWith("/models/refresh")) return handleRefresh(request);
    if (pathname.endsWith("/models")) return Response.json(catalog([]));
    throw new Error(
      `Unexpected settings request: ${request.method} ${request.url}`,
    );
  };
  const user = userEvent.setup();
  const view = renderDialog(client);
  t.after(async () => {
    await act(async () => {
      view.unmount();
      // Radix restores focus on a timer when its dialog scope unmounts.
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    client.clear();
    globalThis.fetch = originalFetch;
  });
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Connections" }));
  await user.click(
    await view.findByRole("button", { name: "Edit OpenAI connection" }),
  );
  return { client, user, view };
}

test("settings dialog shows extraction defaults and saves concurrency overrides", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = createQueryClient();
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
    useSettingsStore.getState().reset();
    window.localStorage.clear();
  });

  useSettingsStore.getState().reset();
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction"))
      return Response.json(extractionSettings());
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (request.url.endsWith("/settings/external-sources"))
      return Response.json(externalSourceSettings());
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([providerSummary()]);
    }
    if (request.url.endsWith("/llm/route-options"))
      return Response.json({ models: [] });
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json(
        ["agent_chat", "statement_extraction", "subagent_default"].map(
          (taskKind) =>
            taskKind === "statement_extraction"
              ? {
                  taskKind,
                  configured: true,
                  available: true,
                  providerSlug: "openai",
                  providerDisplayName: "OpenAI",
                  modelDisplayName: "Environment extraction model",
                  remoteModelId: "environment-extraction-model",
                  reasoningEffort: null,
                }
              : {
                  taskKind,
                  configured: false,
                  available: false,
                  providerSlug: null,
                  providerDisplayName: null,
                  modelDisplayName: null,
                  remoteModelId: null,
                  reasoningEffort: null,
                },
        ),
      );
    }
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
    assert.ok(within(languagePanel).getByLabelText("Statement extraction"));
  });
  assert.equal(
    (
      within(languagePanel).getByLabelText(
        "Statement extraction",
      ) as HTMLSelectElement
    ).selectedOptions[0]?.textContent,
    "OpenAI / Environment extraction model (current default)",
  );
  const chunkLimit = within(languagePanel).getByLabelText(
    "Extraction chunk size",
  ) as HTMLInputElement;
  await waitFor(() => assert.equal(chunkLimit.value, "30000"));
  const concurrency = within(languagePanel).getByLabelText(
    "Extraction concurrency",
  ) as HTMLInputElement;
  await waitFor(() => assert.equal(concurrency.value, "3"));
  assert.equal(useSettingsStore.getState().extractionConcurrency, undefined);
  await user.clear(concurrency);
  await user.type(concurrency, "4");
  assert.equal(useSettingsStore.getState().extractionConcurrency, 4);
  await user.clear(chunkLimit);
  await user.type(chunkLimit, "9000");
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);
  assert.equal(useSettingsStore.getState().extractionConcurrency, 4);
  await user.clear(concurrency);
  await user.type(concurrency, "1.5");
  assert.equal(concurrency.getAttribute("aria-invalid"), "true");
  await user.tab();
  assert.equal(concurrency.value, "1");
  await user.clear(concurrency);
  await user.tab();
  assert.equal(concurrency.value, "3");
  assert.equal(useSettingsStore.getState().extractionConcurrency, undefined);
  await user.clear(concurrency);
  await user.type(concurrency, "4");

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
  assert.equal(
    (view.getByLabelText("Extraction concurrency") as HTMLInputElement).value,
    "4",
  );
  assert.equal(useSettingsStore.getState().extractionChunkLimit, 9000);
  await user.click(view.getByRole("button", { name: "Close" }));
});

test("invalid provider catalog leaves other model routes available", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = createQueryClient();
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
  });

  const catalogError = "Stored model discovery observation is invalid.";
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction"))
      return Response.json(extractionSettings());
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (request.url.endsWith("/settings/external-sources"))
      return Response.json(externalSourceSettings());
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([
        providerSummary({
          connected: true,
          connection_enabled: true,
          catalog_error: catalogError,
        }),
        providerSummary({
          slug: "groq",
          display_name: "Groq",
          default_base_url: "https://api.groq.com/openai/v1",
          connected: true,
          connection_enabled: true,
        }),
      ]);
    }
    if (request.url.endsWith("/llm/task-selections")) return Response.json([]);
    if (request.url.endsWith("/llm/route-options")) {
      return Response.json({
        models: [
          {
            provider_slug: "groq",
            provider_display_name: "Groq",
            remote_model_id: "valid-model",
            model_display_name: "Valid model",
            api_protocol: "chat_completions",
            supported_protocols: ["chat_completions"],
            preferred_protocol: "chat_completions",
            reasoning_control: null,
          },
        ],
      });
    }
    throw new Error(`Unexpected settings request: ${request.url}`);
  };

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));

  assert.ok(
    await view.findByText(
      `OpenAI: ${catalogError} Other providers remain available.`,
    ),
  );
  assert.deepEqual(
    within(view.getByLabelText("Statement extraction"))
      .getAllByRole("option")
      .map((option) => option.textContent),
    ["Choose a connected model", "Groq / Valid model"],
  );

  await user.click(view.getByRole("tab", { name: "Connections" }));
  const providerSelect = view.getByLabelText("Provider") as HTMLSelectElement;
  await waitFor(() =>
    assert.equal(
      providerSelect.selectedOptions[0]?.textContent,
      "OpenAI · connected · invalid catalog",
    ),
  );
  assert.ok(view.getByRole("alert", { name: "" }));
  assert.ok(view.getByText(catalogError));
  assert.equal(
    view.queryByRole("button", { name: "Try live discovery" }),
    null,
  );
});

test("statement extraction routes include Responses and save symbolic selections", async (t) => {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  const updates: unknown[] = [];
  const provider = {
    ...providerSummary({
      slug: "zai",
      display_name: "Z.ai",
      default_base_url: "https://api.z.ai/api/paas/v4",
      connected: true,
      connection_enabled: true,
      enabled_model_count: 3,
      catalog_model_count: 3,
    }),
  };
  const models = [
    {
      api_protocol: "chat_completions",
      remote_model_id: "glm-5.3",
      display_name: "GLM-5.3",
      editable: false,
      reasoning_control: {
        kind: "effort",
        options: ["low", "high", "max"],
        default: "max",
      },
    },
    {
      api_protocol: "responses",
      remote_model_id: "glm-responses",
      display_name: "GLM Responses",
      editable: false,
      reasoning_control: null,
    },
    {
      api_protocol: "chat_completions",
      remote_model_id: "glm-5-turbo",
      display_name: "GLM-5-Turbo",
      editable: false,
      reasoning_control: {
        kind: "toggle",
        options: ["none", "default"],
        default: "default",
      },
    },
  ];
  const taskSelections = [
    {
      taskKind: "agent_chat",
      configured: true,
      available: true,
      providerSlug: provider.slug,
      remoteModelId: "glm-5.3",
      providerDisplayName: "Z.ai",
      modelDisplayName: "GLM-5.3",
      reasoningEffort: null,
    },
    {
      taskKind: "statement_extraction",
      configured: true,
      available: true,
      providerSlug: provider.slug,
      remoteModelId: "glm-5.3",
      providerDisplayName: "Z.ai",
      modelDisplayName: "GLM-5.3",
      reasoningEffort: null,
    },
    {
      taskKind: "subagent_default",
      configured: false,
      available: false,
      providerSlug: null,
      remoteModelId: null,
      providerDisplayName: null,
      modelDisplayName: null,
      reasoningEffort: null,
    },
  ];

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction"))
      return Response.json(extractionSettings());
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    if (request.url.endsWith("/llm/providers"))
      return Response.json([provider]);
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json(taskSelections);
    }
    if (request.url.endsWith("/llm/route-options"))
      return Response.json({
        models: models.map((model) => ({
          provider_slug: provider.slug,
          provider_display_name: provider.display_name,
          remote_model_id: model.remote_model_id,
          model_display_name: model.display_name,
          api_protocol: model.api_protocol,
          reasoning_control: model.reasoning_control,
        })),
      });
    if (
      request.method === "PUT" &&
      request.url.endsWith("/llm/task-selections/statement_extraction")
    ) {
      updates.push(JSON.parse(await request.clone().text()) as unknown);
      return Response.json({ ...taskSelections[1], reasoningEffort: "high" });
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

  const extractionReasoning = await view.findByLabelText(
    "Statement extraction reasoning effort",
  );
  const extractionRoute = view.getByLabelText("Statement extraction");
  assert.deepEqual(
    within(extractionRoute)
      .getAllByRole("option")
      .map((option) => option.textContent),
    [
      "Choose a connected model",
      "Z.ai / GLM-5.3",
      "Z.ai / GLM Responses",
      "Z.ai / GLM-5-Turbo",
    ],
  );
  assert.equal(
    view.queryByText(
      "Models unsupported for statement extraction remain available for chat.",
    ),
    null,
  );
  assert.equal((extractionReasoning as HTMLSelectElement).value, "max");
  assert.deepEqual(
    within(extractionReasoning)
      .getAllByRole("option")
      .map((option) => option.textContent),
    ["Low", "High", "Max"],
  );
  await user.selectOptions(extractionReasoning, "high");
  await waitFor(() => {
    assert.deepEqual(updates[0], {
      providerSlug: provider.slug,
      remoteModelId: "glm-5.3",
      reasoningEffort: "high",
    });
  });
  await waitFor(() =>
    assert.equal(
      client.isMutating({ mutationKey: mutationKeys.llmTaskSelection() }),
      0,
    ),
  );

  await user.selectOptions(
    extractionRoute,
    JSON.stringify([provider.slug, "glm-responses"]),
  );
  await waitFor(() => {
    assert.deepEqual(updates[1], {
      providerSlug: provider.slug,
      remoteModelId: "glm-responses",
    });
  });
});

test("conversation title routing supports a separate model and chat inheritance", async (t) => {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  const titleSelection: Record<string, unknown> = {
    taskKind: "title_generation",
    configured: true,
    available: false,
    providerSlug: "missing-provider",
    remoteModelId: "missing-model",
    providerDisplayName: "Missing provider",
    modelDisplayName: "Missing model",
    reasoningEffort: null,
  };
  const updates: unknown[] = [];
  let deleteRequests = 0;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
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
      return Response.json([
        providerSummary({
          connected: true,
          connection_enabled: true,
          enabled_model_count: 1,
        }),
      ]);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json([
        {
          taskKind: "statement_extraction",
          configured: false,
          available: false,
          providerSlug: null,
          remoteModelId: null,
          providerDisplayName: null,
          modelDisplayName: null,
          reasoningEffort: null,
        },
        titleSelection,
      ]);
    }
    if (request.url.endsWith("/llm/route-options")) {
      return Response.json({
        models: [
          {
            provider_slug: "openai",
            provider_display_name: "OpenAI",
            remote_model_id: "gpt-title",
            model_display_name: "GPT Title",
            api_protocol: "responses",
            reasoning_control: null,
          },
        ],
      });
    }
    if (
      request.method === "PUT" &&
      request.url.endsWith("/llm/task-selections/title_generation")
    ) {
      updates.push(await request.clone().json());
      Object.assign(titleSelection, {
        configured: true,
        available: true,
        providerSlug: "openai",
        remoteModelId: "gpt-title",
        providerDisplayName: "OpenAI",
        modelDisplayName: "GPT Title",
      });
      return Response.json(titleSelection);
    }
    if (
      request.method === "DELETE" &&
      request.url.endsWith("/llm/task-selections/title_generation")
    ) {
      deleteRequests += 1;
      Object.assign(titleSelection, {
        configured: false,
        available: false,
        providerSlug: null,
        remoteModelId: null,
        providerDisplayName: null,
        modelDisplayName: null,
      });
      return new Response(null, { status: 204 });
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

  const titleRoute = await view.findByLabelText("Conversation titles");
  assert.deepEqual(
    within(titleRoute)
      .getAllByRole("option")
      .map((option) => option.textContent),
    [
      "Same as chat model (default)",
      "Missing provider / Missing model (saved selection) (unavailable)",
      "OpenAI / GPT Title",
    ],
  );
  assert.equal((titleRoute as HTMLSelectElement).disabled, false);
  assert.ok(
    view.getByText(
      "The selected route is unavailable. Choose another connected model.",
    ),
  );

  await user.selectOptions(titleRoute, JSON.stringify(["openai", "gpt-title"]));
  await waitFor(() => {
    assert.deepEqual(updates, [
      {
        providerSlug: "openai",
        remoteModelId: "gpt-title",
      },
    ]);
    assert.equal(
      (titleRoute as HTMLSelectElement).value,
      '["openai","gpt-title"]',
    );
  });

  await user.selectOptions(titleRoute, "");
  await waitFor(() => {
    assert.equal(deleteRequests, 1);
    assert.equal((titleRoute as HTMLSelectElement).value, "");
    assert.equal(
      (titleRoute as HTMLSelectElement).selectedOptions[0]?.textContent,
      "Same as chat model (default)",
    );
  });
});

test("provider connection reveals a searchable credential-gated model checklist", async (t) => {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  const requests: string[] = [];
  const warning = t.mock.method(toast, "warning");
  let connected = false;
  let enabled = false;
  let legacyEnabled = true;
  let discoveryAttempts = 0;
  const knownModel = () =>
    catalogModel({
      remote_model_id: "gpt-5",
      display_name: "GPT-5",
      enabled,
      max_output_tokens: 128_000,
      input_cost_per_token: 0.00000125,
      output_cost_per_token: 0.00001,
      input_modalities: ["text", "image"],
      output_modalities: ["text"],
    });
  const legacyModel = () =>
    catalogModel({
      remote_model_id: "gpt-legacy",
      display_name: "GPT legacy",
      enabled: legacyEnabled,
      available: false,
      deprecated: true,
    });

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(`${request.method} ${request.url}`);
    if (request.url.endsWith("/settings/extraction"))
      return Response.json(extractionSettings());
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings"))
      return Response.json(vectorEmbeddingStatus());
    if (request.url.endsWith("/settings/external-sources"))
      return Response.json(externalSourceSettings());
    if (request.url.endsWith("/llm/task-selections")) return Response.json([]);
    if (request.url.endsWith("/llm/route-options"))
      return Response.json({ models: [] });
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([
        providerSummary({
          connected,
          connection_enabled: connected,
          enabled_model_count: enabled ? 1 : 0,
          catalog_model_count: connected ? 2 : 0,
        }),
        providerSummary({
          slug: "groq",
          display_name: "Groq",
          default_base_url: "https://api.groq.com/openai/v1",
        }),
      ]);
    }
    if (
      request.url.endsWith("/openai/connection") &&
      request.method === "PUT"
    ) {
      connected = true;
      return Response.json({
        base_url_override: null,
        configured: true,
        enabled: true,
      });
    }
    if (request.url.includes("/models/refresh")) {
      discoveryAttempts += 1;
      if (discoveryAttempts === 2) {
        return Response.json(
          catalog([
            catalogModel({
              remote_model_id: "unfiltered-page-zero",
              display_name: "Unfiltered page zero",
            }),
          ]),
        );
      }
      return Response.json(
        {
          error: {
            code: "llm_discovery_unavailable",
            message:
              "Remote model discovery is unavailable; retry from this connection.",
            request_id: "request-discovery",
          },
        },
        { status: 503 },
      );
    }
    if (request.url.includes("/models/gpt-5/enable")) {
      enabled = true;
      return Response.json(knownModel());
    }
    if (
      request.url.includes("/models/gpt-legacy/enable") &&
      request.method === "DELETE"
    ) {
      legacyEnabled = false;
      return new Response(null, { status: 204 });
    }
    if (new URL(request.url).pathname.endsWith("/models")) {
      const requestUrl = new URL(request.url);
      return Response.json(
        catalog(
          [
            knownModel(),
            legacyModel(),
            catalogModel({
              remote_model_id: "unknown-model",
              display_name: "Unknown model",
              api_protocol: null,
              preferred_protocol: null,
              supported_protocols: [],
              available: true,
            }),
          ],
          {
            total: 60,
            offset: Number(requestUrl.searchParams.get("offset") ?? 0),
          },
        ),
      );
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

  await view.findByRole("option", { name: "OpenAI" });
  assert.ok(view.getByRole("option", { name: "Groq" }));
  assert.equal(view.queryByText("GPT-5"), null);
  assert.equal(view.queryByLabelText("Search models"), null);
  assert.equal(view.queryByLabelText("Base API URL"), null);
  assert.ok(view.getByRole("button", { name: "Advanced" }));

  await user.type(view.getByLabelText("API key"), "write-only-secret");
  await user.click(view.getByRole("button", { name: "Connect" }));
  await view.findByLabelText("Search models");
  assert.ok(view.getByText("GPT-5"));
  assert.ok(view.getByText(/128,000 max output tokens/));
  assert.ok(view.getByText(/Input modalities: text, image/));
  assert.equal(view.getAllByText(/Output limit unknown/).length, 2);
  const unknownToggle = view.getByLabelText("Enable Unknown model");
  assert.equal((unknownToggle as HTMLInputElement).disabled, false);
  assert.equal(view.queryByText("Unknown model (unavailable)"), null);
  assert.equal(
    requests.filter((request) => request.includes("models/refresh")).length,
    1,
  );
  await waitFor(() => assert.equal(warning.mock.callCount(), 1));
  assert.equal(
    warning.mock.calls[0]?.arguments[0],
    "The connection was saved, but models could not be loaded.",
  );
  assert.equal(
    warning.mock.calls[0]?.arguments[1]?.description,
    "Check the API key and base URL. The app will try again later.",
  );

  await user.type(view.getByLabelText("Search models"), "gpt");
  await waitFor(() =>
    assert.equal(
      requests.some((request) => request.includes("q=gpt")),
      true,
    ),
  );

  const providerSelect = view.getByLabelText("Provider");
  await user.selectOptions(providerSelect, "groq");
  assert.equal(view.queryByLabelText("Search models"), null);
  await user.selectOptions(providerSelect, "openai");
  assert.equal(
    ((await view.findByLabelText("Search models")) as HTMLInputElement).value,
    "",
  );

  const legacyToggle = view.getByLabelText("Enable GPT legacy");
  assert.equal((legacyToggle as HTMLInputElement).checked, true);
  assert.equal((legacyToggle as HTMLInputElement).disabled, false);
  await user.click(legacyToggle);
  await waitFor(() => assert.equal(legacyEnabled, false));

  await user.click(view.getByLabelText("Enable GPT-5"));
  await waitFor(() =>
    assert.equal(
      requests.some((request) => request.includes("/models/gpt-5/enable")),
      true,
    ),
  );
  await waitFor(() =>
    assert.equal(
      (view.getByLabelText("Enable GPT-5") as HTMLInputElement).checked,
      true,
    ),
  );
  await user.type(view.getByLabelText("Search models"), "gpt");
  await waitFor(() =>
    assert.ok(requests.some((request) => request.includes("q=gpt"))),
  );
  await user.click(view.getByRole("button", { name: "Next" }));
  await waitFor(() =>
    assert.ok(
      requests.some(
        (request) => request.includes("q=gpt") && request.includes("offset=50"),
      ),
    ),
  );

  assert.equal(warning.mock.callCount(), 1);
  assert.equal(discoveryAttempts, 1);
  assert.equal(
    view.queryByRole("button", { name: "Try live discovery" }),
    null,
  );
  assert.ok(view.getByText("GPT-5"));
});

test("new OpenCode connections require an explicit empty base API URL", async (t) => {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  const connectionPuts: unknown[] = [];
  let discoveryAttempts = 0;
  let connected = false;
  const provider = () =>
    providerSummary({
      slug: "opencode",
      display_name: "OpenCode Zen",
      default_base_url: null,
      credential_fields: [
        {
          key: "base_url",
          label: "Base API URL",
          required: true,
          secret: false,
        },
        { key: "api_key", label: "API key", required: true, secret: true },
      ],
      connected,
      connection_enabled: connected,
    });

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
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
      return Response.json([provider()]);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json([]);
    }
    if (request.url.endsWith("/llm/route-options")) {
      return Response.json({ models: [] });
    }
    if (request.url.endsWith("/models/refresh")) {
      discoveryAttempts += 1;
      return Response.json(catalog([]));
    }
    if (new URL(request.url).pathname.endsWith("/models")) {
      return Response.json(catalog([]));
    }
    if (
      request.method === "PUT" &&
      request.url.endsWith("/llm/providers/opencode/connection")
    ) {
      connectionPuts.push(await request.clone().json());
      connected = true;
      return Response.json({
        base_url_override: "https://gateway.example/api/v1",
        configured: true,
        enabled: true,
      });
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

  const baseUrl = await view.findByLabelText("Base API URL");
  const apiKey = view.getByLabelText("API key");
  const connect = view.getByRole("button", { name: "Connect" });
  assert.equal((baseUrl as HTMLInputElement).value, "");
  assert.equal((baseUrl as HTMLInputElement).required, true);
  assert.equal((connect as HTMLButtonElement).disabled, true);
  assert.equal(view.queryByDisplayValue("https://opencode.ai/zen/v1"), null);
  assert.equal(
    document.body.textContent?.includes("https://opencode.ai/zen/v1"),
    false,
  );

  await user.type(apiKey, "write-only-secret");
  assert.equal((connect as HTMLButtonElement).disabled, true);
  assert.deepEqual(connectionPuts, []);

  await user.type(baseUrl, "https://gateway.example/api/v1");
  await user.click(connect);
  await waitFor(() => {
    assert.deepEqual(connectionPuts, [
      {
        api_key: "write-only-secret",
        base_url_override: "https://gateway.example/api/v1",
        enabled: true,
      },
    ]);
    assert.equal(discoveryAttempts, 1);
  });
});

for (const editedField of ["API key", "Base API URL"] as const) {
  test(`connection save preserves newer ${editedField} after save and refresh settle`, async (t) => {
    const pendingSave = deferred<Response>();
    const pendingRefresh = deferred<Response>();
    const writes: unknown[] = [];
    const refreshStarted = deferred<void>();
    const savedConnection = {
      base_url_override: "https://saved.example/v1",
      configured: true,
      enabled: true,
    };
    const { client, user, view } = await renderConnectionEditor(
      t,
      async (request) => {
        if (request.method === "GET") return Response.json(savedConnection);
        writes.push(await request.json());
        return pendingSave.promise;
      },
      async () => {
        refreshStarted.resolve();
        return pendingRefresh.promise;
      },
    );
    try {
      await user.type(await view.findByLabelText("API key"), "submitted-key");
      await user.click(view.getByRole("button", { name: "Advanced" }));
      await user.click(view.getByRole("button", { name: "Save Changes" }));
      await waitFor(() => assert.equal(writes.length, 1));
      assert.deepEqual(writes, [
        {
          api_key: "submitted-key",
          enabled: true,
          base_url_override: savedConnection.base_url_override,
        },
      ]);
      if (editedField === "Base API URL") {
        await act(async () => {
          pendingSave.resolve(Response.json(savedConnection));
          await refreshStarted.promise;
        });
      }
      const nextValue =
        editedField === "API key" ? "newer-key" : "https://newer.example/v1";
      await user.click(view.getByLabelText(editedField));
      await user.keyboard("{Control>}a{/Control}{Backspace}");
      await user.type(view.getByLabelText(editedField), nextValue);
      assert.equal(
        (view.getByLabelText(editedField) as HTMLInputElement).value,
        nextValue,
      );
      await act(async () => {
        pendingSave.resolve(Response.json(savedConnection));
        await refreshStarted.promise;
        pendingRefresh.resolve(Response.json(catalog([])));
        await waitForModelCatalogMutationSettlement(client);
      });
      assert.equal(
        (view.getByLabelText(editedField) as HTMLInputElement).value,
        nextValue,
      );
      assert.equal(
        (
          view.getByRole("button", {
            name: "Save Changes",
          }) as HTMLButtonElement
        ).disabled,
        false,
      );
    } finally {
      await act(async () => {
        pendingSave.resolve(Response.json(savedConnection));
        pendingRefresh.resolve(Response.json(catalog([])));
        if (writes.length > 0) await refreshStarted.promise;
        await waitForModelCatalogMutationSettlement(client);
      });
    }
  });
}

test("connection save completion preserves another provider's active editor", async (t) => {
  const pendingSave = deferred<Response>();
  const pendingRefresh = deferred<Response>();
  const refreshStarted = deferred<void>();
  const writes: string[] = [];
  const refreshes: string[] = [];
  const savedConnection = {
    base_url_override: "https://saved.example/v1",
    configured: true,
    enabled: true,
  };
  const { client, user, view } = await renderConnectionEditor(
    t,
    async (request) => {
      if (request.method === "GET") return Response.json(savedConnection);
      writes.push(request.url);
      return pendingSave.promise;
    },
    async (request) => {
      refreshes.push(request.url);
      refreshStarted.resolve();
      return pendingRefresh.promise;
    },
  );
  const invalidate = t.mock.method(client, "invalidateQueries");
  try {
    await user.type(await view.findByLabelText("API key"), "submitted-key");
    await user.click(view.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => assert.equal(writes.length, 1));
    await user.selectOptions(view.getByLabelText("Provider"), "groq");
    await user.click(
      view.getByRole("button", { name: "Edit Groq connection" }),
    );
    await user.type(await view.findByLabelText("API key"), "groq-draft-key");
    await user.click(view.getByRole("button", { name: "Advanced" }));
    await user.clear(view.getByLabelText("Base API URL"));
    await user.type(
      view.getByLabelText("Base API URL"),
      "https://groq-draft.example/v1",
    );
    await act(async () => {
      pendingSave.resolve(Response.json(savedConnection));
      await refreshStarted.promise;
      pendingRefresh.resolve(Response.json(catalog([])));
      await waitForModelCatalogMutationSettlement(client);
    });
    assert.deepEqual(writes, [
      `${apiUrl}/api/v1/llm/providers/openai/connection`,
    ]);
    assert.deepEqual(refreshes, [
      `${apiUrl}/api/v1/llm/providers/openai/models/refresh`,
    ]);
    const invalidatedKeys = invalidate.mock.calls.map(
      (call) => call.arguments[0]?.queryKey,
    );
    assert.ok(
      invalidatedKeys.some(
        (key) =>
          JSON.stringify(key) ===
          JSON.stringify(queryKeys.llmConnection("openai")),
      ),
    );
    assert.equal(
      invalidatedKeys.some(
        (key) =>
          JSON.stringify(key) ===
          JSON.stringify(queryKeys.llmConnection("groq")),
      ),
      false,
    );
    assert.ok(view.getByRole("heading", { name: "Edit Groq Connection" }));
    assert.equal(
      (view.getByLabelText("API key") as HTMLInputElement).value,
      "groq-draft-key",
    );
    assert.equal(
      (view.getByLabelText("Base API URL") as HTMLInputElement).value,
      "https://groq-draft.example/v1",
    );
    assert.equal(
      (view.getByRole("button", { name: "Save Changes" }) as HTMLButtonElement)
        .disabled,
      false,
    );
    // Explicit provider switches still discard the editor being left.
    await user.selectOptions(view.getByLabelText("Provider"), "openai");
    await user.click(
      view.getByRole("button", { name: "Edit OpenAI connection" }),
    );
    assert.equal(
      ((await view.findByLabelText("API key")) as HTMLInputElement).value,
      "",
    );
    await user.selectOptions(view.getByLabelText("Provider"), "groq");
    assert.equal(view.queryByLabelText("API key"), null);
    await user.click(
      view.getByRole("button", { name: "Edit Groq connection" }),
    );
    assert.equal(
      ((await view.findByLabelText("API key")) as HTMLInputElement).value,
      "",
    );
    assert.equal(
      (view.getByLabelText("Base API URL") as HTMLInputElement).value,
      savedConnection.base_url_override,
    );
  } finally {
    await act(async () => {
      pendingSave.resolve(Response.json(savedConnection));
      pendingRefresh.resolve(Response.json(catalog([])));
      if (writes.length > 0) await refreshStarted.promise;
      await waitForModelCatalogMutationSettlement(client);
    });
  }
});

test("failed cold connection read blocks replacement until retry restores its custom endpoint", async (t) => {
  const writes: unknown[] = [];
  let reads = 0;
  const savedConnection = {
    base_url_override: "https://custom-endpoint.example/v1",
    configured: true,
    enabled: true,
  };
  const { user, view } = await renderConnectionEditor(
    t,
    async (request) => {
      if (request.method === "GET") {
        reads += 1;
        return reads === 1
          ? Response.json({ detail: "Connection unavailable" }, { status: 503 })
          : Response.json(savedConnection);
      }
      writes.push(await request.json());
      return Response.json(savedConnection);
    },
    async () => Response.json(catalog([])),
  );
  await view.findByText("Unable to load the saved connection.");
  assert.equal(view.queryByLabelText("API key"), null);
  assert.equal(view.queryByRole("button", { name: "Save Changes" }), null);
  assert.deepEqual(writes, []);
  await user.click(view.getByRole("button", { name: "Retry connection" }));
  await user.type(await view.findByLabelText("API key"), "replacement-key");
  await user.click(view.getByRole("button", { name: "Advanced" }));
  assert.equal(
    (view.getByLabelText("Base API URL") as HTMLInputElement).value,
    savedConnection.base_url_override,
  );
  await user.click(view.getByRole("button", { name: "Save Changes" }));
  await view.findByLabelText("Search models");
  assert.deepEqual(writes, [
    {
      api_key: "replacement-key",
      base_url_override: savedConnection.base_url_override,
      enabled: true,
    },
  ]);
});

test("failed connection save retains the editable draft for retry", async (t) => {
  const error = t.mock.method(toast, "error");
  const writes: unknown[] = [];
  let refreshes = 0;
  const savedConnection = {
    base_url_override: "https://custom-endpoint.example/v1",
    configured: true,
    enabled: true,
  };
  const { user, view } = await renderConnectionEditor(
    t,
    async (request) => {
      if (request.method === "GET") return Response.json(savedConnection);
      writes.push(await request.json());
      return writes.length === 1
        ? Response.json({ detail: "Save unavailable" }, { status: 503 })
        : Response.json(savedConnection);
    },
    async () => {
      refreshes += 1;
      return Response.json(catalog([]));
    },
  );
  await user.type(await view.findByLabelText("API key"), "retry-key");
  await user.click(view.getByRole("button", { name: "Advanced" }));
  await user.click(view.getByLabelText("Base API URL"));
  await user.keyboard("{Control>}a{/Control}{Backspace}");
  await user.type(
    view.getByLabelText("Base API URL"),
    "https://retry-endpoint.example/v1",
  );
  await user.click(view.getByRole("button", { name: "Save Changes" }));
  await waitFor(() => {
    assert.equal(
      error.mock.calls[0]?.arguments[0],
      "Unable to save the connection.",
    );
    assert.equal(
      (view.getByRole("button", { name: "Save Changes" }) as HTMLButtonElement)
        .disabled,
      false,
    );
  });
  assert.equal(refreshes, 0);
  assert.equal(
    (view.getByLabelText("API key") as HTMLInputElement).value,
    "retry-key",
  );
  assert.equal(
    (view.getByLabelText("Base API URL") as HTMLInputElement).value,
    "https://retry-endpoint.example/v1",
  );
  await user.click(view.getByRole("button", { name: "Save Changes" }));
  await view.findByLabelText("Search models");
  assert.equal(refreshes, 1);
  assert.deepEqual(
    writes,
    Array(2).fill({
      api_key: "retry-key",
      base_url_override: "https://retry-endpoint.example/v1",
      enabled: true,
    }),
  );
});

test("automatic model refresh retains its initiating provider after selection changes", async (t) => {
  const client = createQueryClient();
  client.setQueryDefaults(queryKeys.llmModels("openai"), {
    staleTime: Infinity,
  });
  const pendingDiscovery = deferred<Response>();
  const originalFetch = globalThis.fetch;
  const discoveryTargets: string[] = [];
  let openaiDiscovered = false;
  const providers = [
    providerSummary({
      connected: true,
      connection_enabled: true,
      catalog_model_count: 1,
      catalog_refresh_required: true,
    }),
    providerSummary({
      slug: "groq",
      display_name: "Groq",
      default_base_url: "https://api.groq.com/openai/v1",
      connected: true,
      connection_enabled: true,
      catalog_model_count: 1,
    }),
  ];

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings")) {
      return Response.json(vectorEmbeddingStatus());
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    if (request.url.endsWith("/llm/providers")) {
      return Response.json(providers);
    }
    if (request.url.endsWith("/llm/task-selections")) return Response.json([]);
    if (request.url.endsWith("/llm/route-options")) {
      return Response.json({ models: [] });
    }
    if (url.pathname.endsWith("/models/refresh")) {
      const providerSlug = url.pathname.split("/").at(-3);
      assert.ok(providerSlug);
      discoveryTargets.push(providerSlug);
      return pendingDiscovery.promise;
    }
    if (url.pathname.endsWith("/models")) {
      const providerSlug = url.pathname.split("/").at(-2);
      assert.ok(providerSlug);
      return Response.json(
        catalog([
          catalogModel({
            remote_model_id:
              providerSlug === "openai" && openaiDiscovered
                ? "openai-discovered-model"
                : `${providerSlug}-model`,
            display_name:
              providerSlug === "openai" && openaiDiscovered
                ? "OpenAI discovered model"
                : `${providerSlug} model`,
          }),
        ]),
      );
    }
    throw new Error(
      `Unexpected settings request: ${request.method} ${request.url}`,
    );
  };
  t.after(async () => {
    try {
      await act(async () => {
        pendingDiscovery.resolve(Response.json(catalog([])));
        await pendingDiscovery.promise;
        await waitForModelCatalogMutationSettlement(client);
        client.clear();
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Connections" }));
  await waitFor(() => assert.deepEqual(discoveryTargets, ["openai"]));

  const providerSelect = view.getByLabelText("Provider") as HTMLSelectElement;
  assert.equal(providerSelect.disabled, false);
  await user.selectOptions(providerSelect, "groq");
  await view.findByText("groq model");
  assert.equal(providerSelect.disabled, false);
  assert.equal(
    view.queryByRole("button", { name: "Try live discovery" }),
    null,
  );

  await act(async () => {
    openaiDiscovered = true;
    pendingDiscovery.resolve(Response.json(catalog([])));
  });
  await waitFor(() => {
    assert.deepEqual(discoveryTargets, ["openai"]);
    assert.equal(providerSelect.value, "groq");
    assert.ok(view.getByText("groq model"));
  });

  await user.selectOptions(providerSelect, "openai");
  await view.findByText("OpenAI discovered model");
});

test("model toggle keeps its initiating request provider and eventually converges", async (t) => {
  const client = createQueryClient();
  const pendingToggle = deferred<Response>();
  const originalFetch = globalThis.fetch;
  const toggleTargets: string[] = [];
  let openaiEnabled = false;
  const providers = [
    providerSummary({
      connected: true,
      connection_enabled: true,
      catalog_model_count: 1,
    }),
    providerSummary({
      slug: "groq",
      display_name: "Groq",
      default_base_url: "https://api.groq.com/openai/v1",
      connected: true,
      connection_enabled: true,
      catalog_model_count: 1,
    }),
  ];

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
    if (request.url.endsWith("/settings/ocr"))
      return Response.json(glmStatus());
    if (request.url.endsWith("/settings/vector-embeddings")) {
      return Response.json(vectorEmbeddingStatus());
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    if (request.url.endsWith("/llm/providers")) {
      return Response.json(providers);
    }
    if (request.url.endsWith("/llm/task-selections")) return Response.json([]);
    if (request.url.endsWith("/llm/route-options")) {
      return Response.json({ models: [] });
    }
    if (request.method === "PUT" && url.pathname.endsWith("/enable")) {
      const providerSlug = url.pathname.split("/").at(-4);
      assert.ok(providerSlug);
      toggleTargets.push(providerSlug);
      return pendingToggle.promise;
    }
    if (url.pathname.endsWith("/models")) {
      const providerSlug = url.pathname.split("/").at(-2);
      assert.ok(providerSlug);
      return Response.json(
        catalog([
          catalogModel({
            remote_model_id: `${providerSlug}-model`,
            display_name: `${providerSlug} model`,
            enabled: providerSlug === "openai" && openaiEnabled,
          }),
        ]),
      );
    }
    throw new Error(
      `Unexpected settings request: ${request.method} ${request.url}`,
    );
  };
  t.after(async () => {
    try {
      await act(async () => {
        pendingToggle.resolve(
          Response.json(
            catalogModel({
              remote_model_id: "openai-model",
              display_name: "openai model",
              enabled: true,
            }),
          ),
        );
        await pendingToggle.promise;
        await waitForModelCatalogMutationSettlement(client);
        client.clear();
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Connections" }));
  await view.findByText("openai model");

  await user.click(view.getByLabelText("Enable openai model"));
  await waitFor(() => assert.deepEqual(toggleTargets, ["openai"]));

  const providerSelect = view.getByLabelText("Provider") as HTMLSelectElement;
  assert.equal(providerSelect.disabled, false);
  await user.selectOptions(providerSelect, "groq");
  await view.findByText("groq model");
  const groqToggle = view.getByLabelText(
    "Enable groq model",
  ) as HTMLInputElement;
  assert.equal(groqToggle.disabled, true);
  assert.equal(providerSelect.disabled, false);

  await act(async () => {
    openaiEnabled = true;
    pendingToggle.resolve(
      Response.json(
        catalogModel({
          remote_model_id: "openai-model",
          display_name: "openai model",
          enabled: true,
        }),
      ),
    );
  });
  await waitFor(() => {
    assert.equal(groqToggle.disabled, false);
    assert.deepEqual(toggleTargets, ["openai"]);
    assert.equal(providerSelect.value, "groq");
    assert.ok(view.getByText("groq model"));
  });

  await user.selectOptions(providerSelect, "openai");
  await waitFor(() => {
    assert.equal(
      (view.getByLabelText("Enable openai model") as HTMLInputElement).checked,
      true,
    );
  });
});

test("manual connections keep manual model management during automatic refresh", async (t) => {
  const client = createQueryClient();
  const composerCatalogKey = queryKeys.llmChatModelCatalog();
  client.setQueryData(composerCatalogKey, {
    options: [],
    persistedOptionKey: null,
    persistedReasoningEffort: null,
  });
  const originalFetch = globalThis.fetch;
  const requests: Array<{ method: string; url: string; body?: unknown }> = [];
  const customUrlSave = deferred<Response>();
  const defaultUrlSave = deferred<Response>();
  let openaiPatchCount = 0;
  const providers = [
    providerSummary({
      slug: "openai-compatible",
      display_name: "Compatible server",
      default_base_url: null,
      supports_manual_models: true,
      credential_fields: [
        {
          key: "base_url",
          label: "Base API URL",
          required: true,
          secret: false,
        },
        { key: "api_key", label: "API key", required: true, secret: true },
      ],
      connected: true,
      connection_enabled: true,
      enabled_model_count: 1,
      catalog_model_count: 2,
    }),
    providerSummary({
      slug: "openai",
      display_name: "OpenAI",
      default_base_url: "https://api.openai.com/v1",
      supports_manual_models: false,
      connected: true,
      connection_enabled: true,
    }),
  ];
  const connections: Record<
    string,
    {
      base_url_override: string | null;
      enabled: boolean;
      configured: boolean;
    }
  > = {
    "openai-compatible": {
      base_url_override: "http://localhost:8000/v1",
      enabled: true,
      configured: true,
    },
    openai: {
      base_url_override: "https://openai-existing.example/v1",
      enabled: true,
      configured: true,
    },
  };
  const manualModel = catalogModel({
    remote_model_id: "local/model-v1",
    display_name: "Local model",
    editable: true,
    enabled: true,
    catalog_source: "manual",
  });
  const discoveredModel = {
    ...manualModel,
    remote_model_id: "discovered/model-v2",
    display_name: "Discovered model",
    editable: false,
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

    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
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
            configured: false,
            available: false,
            providerSlug: null,
            providerDisplayName: null,
            modelDisplayName: null,
            remoteModelId: null,
            reasoningEffort: null,
          }),
        ),
      );
    }
    if (request.url.endsWith("/llm/route-options"))
      return Response.json({ models: [] });
    if (request.url.includes("/models/refresh"))
      return Response.json(catalog([manualModel]));
    if (
      request.method === "PATCH" &&
      request.url.endsWith("/models/local%2Fmodel-v1")
    ) {
      const body = JSON.parse(await request.clone().text()) as {
        display_name?: string;
      };
      return Response.json({
        ...manualModel,
        ...body,
      });
    }
    if (new URL(request.url).pathname.endsWith("/models")) {
      if (request.method === "POST") {
        return Response.json(
          {
            ...manualModel,
            remote_model_id: "local/new-model",
            display_name: "New local model",
          },
          { status: 201 },
        );
      }
      const compatible = request.url.includes("openai-compatible");
      return Response.json(
        catalog(compatible ? [manualModel, discoveredModel] : []),
      );
    }
    if (request.url.endsWith("/connection")) {
      const providerSlug = request.url.includes("openai-compatible")
        ? "openai-compatible"
        : "openai";
      if (request.method === "PUT") {
        return Response.json(connections[providerSlug]);
      }
      if (request.method === "PATCH") {
        const pending = [customUrlSave, defaultUrlSave][openaiPatchCount];
        openaiPatchCount += 1;
        if (!pending) throw new Error("Unexpected extra OpenAI URL update");
        return pending.promise;
      }
      return Response.json(connections[providerSlug]);
    }
    throw new Error(
      `Unexpected settings request: ${request.method} ${request.url}`,
    );
  };
  t.after(async () => {
    try {
      await act(async () => {
        customUrlSave.resolve(Response.json(connections.openai));
        defaultUrlSave.resolve(Response.json(connections.openai));
        await Promise.all([customUrlSave.promise, defaultUrlSave.promise]);
        client.clear();
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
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
  assert.ok(
    view.getByText("Add the exact model ID accepted by this provider."),
  );
  assert.equal(view.queryByLabelText("Base API URL"), null);
  await user.click(
    view.getByRole("button", {
      name: "Edit Compatible server connection",
    }),
  );
  assert.equal(
    (view.getByLabelText("Base API URL") as HTMLInputElement).value,
    "http://localhost:8000/v1",
  );

  const baseApiUrl = view.getByLabelText("Base API URL");
  await user.type(view.getByLabelText("API key"), "write-only");
  await user.clear(baseApiUrl);
  await user.type(baseApiUrl, "https://opencode.ai/zen/v1/responses");
  assert.ok(
    view.getByText(
      "Enter the Base API URL without /responses or /chat/completions.",
    ),
  );
  assert.equal(
    (view.getByRole("button", { name: "Save Changes" }) as HTMLButtonElement)
      .disabled,
    true,
  );
  assert.equal(
    requests.some(
      ({ method, url }) =>
        method === "PUT" && url.endsWith("openai-compatible/connection"),
    ),
    false,
  );
  await user.clear(baseApiUrl);
  await user.type(baseApiUrl, "http://localhost:9000/v1");
  await user.click(view.getByRole("button", { name: "Save Changes" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url }) =>
          method === "PUT" && url.endsWith("openai-compatible/connection"),
      ),
    );
    assert.equal(client.getQueryState(composerCatalogKey)?.isInvalidated, true);
  });
  assert.equal(
    requests.some(
      ({ method, url }) => method === "POST" && url.endsWith("models/refresh"),
    ),
    true,
  );

  await user.type(view.getByLabelText("Remote model ID"), "local/new-model");
  await user.type(
    view.getByLabelText("Friendly name (optional)"),
    "New local model",
  );
  assert.equal(view.queryByText("API protocol"), null);
  assert.equal(view.queryByText("Chat Completions"), null);
  assert.equal(view.queryByText("Responses API"), null);
  await user.click(view.getByRole("button", { name: "Add model" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url, body }) =>
          method === "POST" &&
          url.endsWith("openai-compatible/models") &&
          JSON.stringify(body) ===
            JSON.stringify({
              remote_model_id: "local/new-model",
              display_name: "New local model",
            }),
      ),
    );
  });

  client.setQueryData(composerCatalogKey, {
    options: [],
    persistedOptionKey: null,
    persistedReasoningEffort: null,
  });
  const existingFriendlyName = view.getByLabelText(
    "Friendly name for local/model-v1",
  );
  await user.clear(existingFriendlyName);
  await user.type(existingFriendlyName, "Renamed local model");
  await user.click(view.getByRole("button", { name: "Save local/model-v1" }));
  await waitFor(() => {
    assert.ok(
      requests.some(
        ({ method, url, body }) =>
          method === "PATCH" &&
          url.endsWith("models/local%2Fmodel-v1") &&
          JSON.stringify(body) ===
            JSON.stringify({ display_name: "Renamed local model" }),
      ),
    );
    assert.equal(client.getQueryState(composerCatalogKey)?.isInvalidated, true);
  });

  await user.selectOptions(view.getByLabelText("Provider"), "openai");
  assert.equal(
    view.queryByRole("button", { name: "Try live discovery" }),
    null,
  );
  assert.equal(view.queryByLabelText("Remote model ID"), null);
  await user.click(
    await view.findByRole("button", { name: "Edit OpenAI connection" }),
  );
  assert.equal(view.queryByLabelText("Base API URL"), null);
  await user.click(view.getByRole("button", { name: "Advanced" }));
  assert.equal(
    (view.getByLabelText("Base API URL") as HTMLInputElement).value,
    "https://openai-existing.example/v1",
  );
  assert.equal((view.getByLabelText("API key") as HTMLInputElement).value, "");
  let saveChanges = view.getByRole("button", { name: "Save Changes" });
  assert.equal((saveChanges as HTMLButtonElement).disabled, true);

  await user.clear(view.getByLabelText("Base API URL"));
  await user.type(
    view.getByLabelText("Base API URL"),
    "https://openai-proxy.example/v1",
  );
  await user.click(saveChanges);
  await waitFor(() => {
    const openaiPatches = requests.filter(
      ({ method, url }) =>
        method === "PATCH" && url.endsWith("openai/connection"),
    );
    assert.deepEqual(
      openaiPatches.map(({ body }) => body),
      [
        {
          base_url_override: "https://openai-proxy.example/v1",
          enabled: true,
        },
      ],
    );
  });
  connections.openai = {
    ...connections.openai,
    base_url_override: "https://openai-proxy.example/v1",
  };
  await act(async () => {
    customUrlSave.resolve(Response.json(connections.openai));
    await customUrlSave.promise;
  });
  await waitFor(() => {
    assert.equal(view.queryByLabelText("Base API URL"), null);
  });

  await user.click(
    view.getByRole("button", { name: "Edit OpenAI connection" }),
  );
  assert.equal(
    (view.getByLabelText("Base API URL") as HTMLInputElement).value,
    "https://openai-proxy.example/v1",
  );
  await user.clear(view.getByLabelText("Base API URL"));
  await user.type(
    view.getByLabelText("Base API URL"),
    "https://api.openai.com/v1",
  );
  saveChanges = view.getByRole("button", { name: "Save Changes" });
  await user.click(saveChanges);
  await waitFor(() => {
    const openaiPatches = requests.filter(
      ({ method, url }) =>
        method === "PATCH" && url.endsWith("openai/connection"),
    );
    assert.deepEqual(
      openaiPatches.map(({ body }) => body),
      [
        {
          base_url_override: "https://openai-proxy.example/v1",
          enabled: true,
        },
        { base_url_override: null, enabled: true },
      ],
    );
  });
  connections.openai = {
    ...connections.openai,
    base_url_override: null,
  };
  await act(async () => {
    defaultUrlSave.resolve(Response.json(connections.openai));
    await defaultUrlSave.promise;
  });
  await waitFor(() => {
    assert.equal(view.queryByLabelText("Base API URL"), null);
  });
  assert.equal(
    requests.filter(
      ({ method, url }) => method === "POST" && url.endsWith("models/refresh"),
    ).length,
    3,
  );
});

test("deleting a provider connection requires confirmation", async (t) => {
  const client = createQueryClient();
  const originalFetch = globalThis.fetch;
  let deleted = false;
  let deleteRequests = 0;
  const provider = {
    ...providerSummary({
      slug: "zai",
      display_name: "Z.ai",
      default_base_url: "https://api.z.ai/api/paas/v4",
      connected: true,
      connection_enabled: true,
    }),
  };

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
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
      return Response.json([
        deleted
          ? { ...provider, connected: false, connection_enabled: false }
          : provider,
      ]);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json([]);
    }
    if (request.url.endsWith("/llm/route-options"))
      return Response.json({ models: [] });
    if (new URL(request.url).pathname.endsWith("/models"))
      return Response.json(catalog([]));
    if (request.url.endsWith("/connection")) {
      if (request.method === "DELETE") {
        deleteRequests += 1;
        deleted = true;
        return new Response(null, { status: 204 });
      }
      return Response.json(
        deleted
          ? null
          : {
              base_url_override: null,
              enabled: true,
              configured: true,
            },
      );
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
  const deleteConnection = await view.findByRole("button", {
    name: "Delete Z.ai connection",
  });

  await user.click(deleteConnection);
  let confirmation = await view.findByRole("dialog", {
    name: "Delete Z.ai Connection?",
  });
  assert.equal(deleteRequests, 0);
  await user.click(
    within(confirmation).getByRole("button", { name: "Cancel" }),
  );
  assert.equal(deleteRequests, 0);

  await user.click(deleteConnection);
  confirmation = await view.findByRole("dialog", {
    name: "Delete Z.ai Connection?",
  });
  await user.click(
    within(confirmation).getByRole("button", { name: "Delete Connection" }),
  );

  await waitFor(() => {
    assert.equal(deleteRequests, 1);
    assert.ok(view.getByText("Not connected."));
  });
  assert.ok(view.getByLabelText("API key"));
});

test("pending OCR save rejects every dialog dismissal and keeps a failure visible", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      if (request.url.endsWith("/settings/extraction")) {
        return Response.json(extractionSettings());
      }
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
          code: "application_preferences_error",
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
      if (request.url.endsWith("/settings/extraction")) {
        return Response.json(extractionSettings());
      }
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
      configured: { provider: "mineru", mineru_path: null },
    }),
  );
  await view.findByText(/Please restart the app/);
  assert.ok(view.getByRole("button", { name: "Save OCR settings" }));

  await user.click(closeButton);
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });
});

test("vector settings save CPU and show the restart-required state", async (t) => {
  const client = createQueryClient();
  const submitted: unknown[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
    if (request.url.endsWith("/settings/vector-embeddings")) {
      if (request.method === "GET") {
        return Response.json(vectorEmbeddingStatus());
      }
      assert.equal(
        request.method,
        "PUT",
        `Unexpected vector settings method: ${request.method}`,
      );
      submitted.push(await request.clone().json());
      return Response.json(vectorEmbeddingStatus("cpu"));
    }
    if (request.url.endsWith("/settings/ocr")) {
      return Response.json(glmStatus());
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    throw new Error(`Unexpected settings request: ${request.url}`);
  };
  t.after(async () => {
    try {
      await act(async () => {
        client.clear();
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Vector embeddings" }));
  const cpu = await view.findByRole("radio", { name: /^CPU/ });
  await user.click(cpu);
  const save = view.getByRole("button", {
    name: "Save vector-embedding settings",
  });
  await user.click(save);

  await waitFor(() => assert.deepEqual(submitted, [{ device: "cpu" }]));
  assert.ok(
    view.getByText("Please restart the app for this change to take effect."),
  );
  assert.equal((cpu as HTMLInputElement).checked, true);
  assert.equal((save as HTMLButtonElement).disabled, true);
});

test("pending vector save blocks close and a failure remains retryable", async (t) => {
  const client = createQueryClient();
  const pendingPuts = [deferred<Response>(), deferred<Response>()];
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
    if (request.url.endsWith("/settings/vector-embeddings")) {
      if (request.method === "GET") {
        return Response.json(vectorEmbeddingStatus());
      }
      assert.equal(
        request.method,
        "PUT",
        `Unexpected vector settings method: ${request.method}`,
      );
      assert.deepEqual(await request.clone().json(), { device: "cpu" });
      const pendingPut = pendingPuts[putCount];
      putCount += 1;
      if (!pendingPut) {
        throw new Error("Unexpected extra vector settings update");
      }
      return pendingPut.promise;
    }
    if (request.url.endsWith("/settings/ocr")) {
      return Response.json(glmStatus());
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json(externalSourceSettings());
    }
    throw new Error(`Unexpected settings request: ${request.url}`);
  };
  t.after(async () => {
    try {
      await act(async () => {
        for (const pendingPut of pendingPuts) {
          pendingPut.resolve(Response.json(vectorEmbeddingStatus("cpu")));
        }
        await Promise.all(pendingPuts.map(({ promise }) => promise));
        client.clear();
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  const user = userEvent.setup();
  const view = renderDialog(client);
  await user.click(view.getByRole("button", { name: "Settings" }));
  await user.click(view.getByRole("tab", { name: "Vector embeddings" }));
  const cpu = await view.findByRole("radio", { name: /^CPU/ });
  await user.click(cpu);
  const save = view.getByRole("button", {
    name: "Save vector-embedding settings",
  });
  await user.click(save);
  await waitFor(() => assert.equal(putCount, 1));

  const close = view.getByRole("button", { name: "Close" });
  await user.click(close);
  assert.ok(view.getByRole("dialog"));

  await act(async () => {
    pendingPuts[0].resolve(
      Response.json(
        {
          error: {
            code: "application_preferences_error",
            message: "Could not write application preferences.",
            request_id: "request-vector-write",
          },
        },
        { status: 500 },
      ),
    );
    await pendingPuts[0].promise;
  });
  assert.equal(
    (await view.findByRole("alert")).textContent,
    "Could not write application preferences.",
  );
  assert.equal((cpu as HTMLInputElement).checked, true);
  assert.equal((save as HTMLButtonElement).disabled, false);

  await user.click(save);
  await waitFor(() => assert.equal(putCount, 2));
  await act(async () => {
    pendingPuts[1].resolve(Response.json(vectorEmbeddingStatus("cpu")));
    await pendingPuts[1].promise;
  });
  await waitFor(() => {
    assert.equal(view.queryByRole("alert"), null);
    assert.ok(
      view.getByText("Please restart the app for this change to take effect."),
    );
    assert.equal((cpu as HTMLInputElement).checked, true);
    assert.equal((save as HTMLButtonElement).disabled, true);
  });

  await user.click(close);
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
});

test("external source mutation stays pending across settings tab navigation", async (t) => {
  const client = createQueryClient();
  const pendingPut = deferred<Response>();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      if (request.url.endsWith("/settings/extraction")) {
        return Response.json(extractionSettings());
      }
      if (request.url.endsWith("/settings/external-sources")) {
        return Response.json(externalSourceSettings());
      }
      return Response.json(glmStatus());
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

test("a pending OCR save blocks close with the shared mutation key", async (t) => {
  const client = createQueryClient();
  const pendingOtherSave = deferred<void>();
  const otherMutation = client.getMutationCache().build(client, {
    mutationFn: () => pendingOtherSave.promise,
    mutationKey: mutationKeys.ocrSettings(),
  });
  const otherExecution = otherMutation.execute(undefined);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json(extractionSettings());
    }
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
  assert.ok(view.getByRole("dialog"));

  await act(async () => {
    pendingOtherSave.resolve();
    await otherExecution;
  });
  await user.click(view.getByRole("button", { name: "Close" }));
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
});
