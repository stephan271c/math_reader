import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createElement } from "react";

import { useSettingsStore } from "@/lib/settings-store";
import { LanguageModelSettingsPanel } from "./language-model-settings-panel";
import { SettingsDialog } from "./settings-dialog";

const apiUrl = "http://model-authority.test";
const providerId = "64e45779-c1f7-5c6a-a2c0-124576870002";
const modelId = "64e45779-c1f7-5c6a-a2c0-124576870102";

test("task routes deliberately enter and leave environment authority", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  const updates: unknown[] = [];
  let authority: "environment" | "registry" = "registry";
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
    useSettingsStore.getState().reset();
    window.localStorage.clear();
  });

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json({ chunk_limit: 30_000 });
    }
    if (request.url.endsWith("/settings/ocr")) {
      return Response.json({
        active: { provider: "glmocr" },
        configured: { provider: "glmocr" },
      });
    }
    if (request.url.endsWith("/settings/vector-embeddings")) {
      return Response.json({
        active: { device: "cpu" },
        configured: { device: "cpu" },
      });
    }
    if (request.url.endsWith("/settings/external-sources")) {
      return Response.json([]);
    }
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([
        {
          id: providerId,
          slug: "openai",
          display_name: "OpenAI",
          default_base_url: "https://api.openai.com/v1",
          discovery_capability: "remote",
        },
      ]);
    }
    if (request.url.endsWith(`/llm/providers/${providerId}/connection`)) {
      return Response.json({
        provider_id: providerId,
        base_url_override: null,
        enabled: true,
        configured: true,
      });
    }
    if (request.url.endsWith(`/llm/providers/${providerId}/models`)) {
      return Response.json({
        provider_id: providerId,
        models: [
          {
            id: modelId,
            provider_id: providerId,
            remote_model_id: "registry-model",
            display_name: "Registry model",
            editable: false,
            available: true,
            reasoning_control: null,
          },
        ],
      });
    }
    if (
      request.url.endsWith("/llm/task-authorities/statement_extraction") &&
      request.method === "PUT"
    ) {
      const update = (await request.json()) as {
        mode: "environment" | "registry";
      };
      updates.push(update);
      authority = update.mode;
      return Response.json(taskSelection(authority));
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json([
        unconfiguredSelection("agent_chat"),
        taskSelection(authority),
        unconfiguredSelection("subagent_default"),
      ]);
    }
    throw new Error(`Unexpected settings request: ${request.url}`);
  };

  const view = render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(SettingsDialog, { apiUrl }),
    ),
  );
  const user = userEvent.setup();
  await user.click(view.getByRole("button", { name: "Settings" }));

  await user.click(
    await view.findByRole("button", { name: "Use environment mode" }),
  );
  await waitFor(() => assert.deepEqual(updates, [{ mode: "environment" }]));
  await user.click(
    await view.findByRole("button", { name: "Leave environment mode" }),
  );
  await waitFor(() =>
    assert.deepEqual(updates, [{ mode: "environment" }, { mode: "registry" }]),
  );
  await view.findByRole("button", { name: "Use environment mode" });
  await user.click(view.getByRole("button", { name: "Close" }));
  await waitFor(() =>
    assert.equal(view.queryByRole("heading", { name: "Configuration" }), null),
  );
  view.unmount();
});

test("environment-only migrated authority does not offer an invalid leave command", async (t) => {
  const originalFetch = globalThis.fetch;
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.endsWith("/settings/extraction")) {
      return Response.json({ chunk_limit: 30_000 });
    }
    if (request.url.endsWith("/llm/providers")) {
      return Response.json([]);
    }
    if (request.url.endsWith("/llm/task-selections")) {
      return Response.json([
        unconfiguredSelection("agent_chat"),
        taskSelection("environment", false),
        unconfiguredSelection("subagent_default"),
      ]);
    }
    throw new Error(`Unexpected model settings request: ${request.url}`);
  };

  const view = render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(LanguageModelSettingsPanel, { apiUrl }),
    ),
  );
  await view.findByLabelText("Statement extraction");
  assert.equal(
    view.queryByRole("button", { name: "Leave environment mode" }),
    null,
  );
  assert.equal(
    view.queryByRole("button", { name: "Use environment mode" }),
    null,
  );
  view.unmount();
});

function taskSelection(
  authority: "environment" | "registry",
  registrySelectionPresent = true,
) {
  return {
    ...unconfiguredSelection("statement_extraction"),
    source: authority,
    configured: true,
    available: true,
    registrySelectionPresent,
    modelId: authority === "registry" ? modelId : null,
    providerDisplayName: "OpenAI",
    modelDisplayName:
      authority === "registry" ? "Registry model" : "Environment model",
    remoteModelId:
      authority === "registry" ? "registry-model" : "environment-model",
  };
}

function unconfiguredSelection(taskKind: string) {
  return {
    taskKind,
    source: "unconfigured",
    configured: false,
    available: false,
    registrySelectionPresent: false,
    modelId: null,
    providerDisplayName: null,
    modelDisplayName: null,
    remoteModelId: null,
    reasoningEffort: null,
  };
}
