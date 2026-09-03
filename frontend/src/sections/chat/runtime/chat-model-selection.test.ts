import assert from "node:assert/strict";
import test from "node:test";

import { withMockFetch, jsonResponse } from "@/test/fetch";
import {
  chatModelRouteKey,
  loadChatModelCatalog,
} from "./chat-model-selection";

test("saved chat selection chooses its concrete option without duplication", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/route-options")) {
        return jsonResponse({
          models: [
            {
              provider_slug: "openai",
              provider_display_name: "OpenAI",
              remote_model_id: "environment-model",
              model_display_name: "Environment model",
              api_protocol: "chat_completions",
              supported_protocols: ["chat_completions"],
              preferred_protocol: "chat_completions",
              reasoning_control: {
                kind: "effort",
                options: ["low", "high"],
                default: "low",
              },
            },
          ],
        });
      }
      if (request.url.endsWith("/llm/task-selections")) {
        return jsonResponse([
          {
            taskKind: "agent_chat",
            configured: true,
            available: true,
            providerSlug: "openai",
            remoteModelId: "environment-model",
            providerDisplayName: "OpenAI",
            modelDisplayName: "Environment model",
            reasoningEffort: "high",
          },
        ]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.equal(catalog.options.length, 1);
  assert.equal(
    catalog.persistedOptionKey,
    chatModelRouteKey({
      providerSlug: "openai",
      remoteModelId: "environment-model",
    }),
  );
  assert.equal(catalog.persistedReasoningEffort, "high");
  assert.deepEqual(catalog.options[0]?.route, {
    providerSlug: "openai",
    remoteModelId: "environment-model",
  });
  assert.equal(catalog.options[0]?.available, true);
});

test("chat options come only from the aggregate enabled route response", async () => {
  const requestedUrls: string[] = [];
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      requestedUrls.push(request.url);
      if (request.url.endsWith("/llm/task-selections")) return jsonResponse([]);
      if (request.url.endsWith("/llm/route-options")) {
        return jsonResponse({
          models: [
            {
              provider_slug: "openai",
              provider_display_name: "OpenAI",
              remote_model_id: "catalog-model",
              model_display_name: "Catalog model",
              api_protocol: "chat_completions",
              supported_protocols: ["chat_completions"],
              preferred_protocol: "chat_completions",
              reasoning_control: null,
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.equal(catalog.options.length, 1);
  assert.equal(catalog.options[0]?.modelName, "Catalog model");
  assert.equal(catalog.options[0]?.available, true);
  assert.equal(
    requestedUrls.some(
      (url) => url.includes("/providers/") || url.endsWith("/llm/providers"),
    ),
    false,
  );
});

test("disabled and disconnected models cannot leak outside route options", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/task-selections")) return jsonResponse([]);
      if (request.url.endsWith("/llm/route-options")) {
        return jsonResponse({
          models: [
            {
              provider_slug: "groq",
              provider_display_name: "Groq",
              remote_model_id: "enabled-model",
              model_display_name: "Enabled model",
              api_protocol: "chat_completions",
              supported_protocols: ["chat_completions"],
              preferred_protocol: "chat_completions",
              reasoning_control: null,
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.deepEqual(
    catalog.options.map((option) => option.modelName),
    ["Enabled model"],
  );
});

test("chat keeps both protocols and labels otherwise identical routes", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/task-selections")) return jsonResponse([]);
      if (request.url.endsWith("/llm/route-options")) {
        return jsonResponse({
          models: [
            {
              provider_slug: "openai-compatible",
              provider_display_name: "Compatible API",
              remote_model_id: "chat-model",
              model_display_name: "Shared display name",
              api_protocol: "chat_completions",
              supported_protocols: ["chat_completions"],
              preferred_protocol: "chat_completions",
              reasoning_control: null,
            },
            {
              provider_slug: "openai-compatible",
              provider_display_name: "Compatible API",
              remote_model_id: "responses-model",
              model_display_name: "Shared display name",
              api_protocol: "responses",
              supported_protocols: ["responses"],
              preferred_protocol: "responses",
              reasoning_control: null,
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.deepEqual(
    catalog.options.map((option) => option.modelName),
    [
      "Shared display name (Chat Completions)",
      "Shared display name (Responses API)",
    ],
  );
});

test("Muse exposes every enriched reasoning effort", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/task-selections")) return jsonResponse([]);
      if (request.url.endsWith("/llm/route-options")) {
        return jsonResponse({
          models: [
            {
              provider_slug: "opencode",
              provider_display_name: "OpenCode Zen",
              remote_model_id: "muse-spark-1.2-contributor-free",
              model_display_name: "Muse Spark",
              api_protocol: "responses",
              supported_protocols: ["responses"],
              preferred_protocol: "responses",
              reasoning_control: {
                kind: "effort",
                options: ["minimal", "low", "medium", "high", "xhigh"],
                default: "medium",
              },
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.deepEqual(catalog.options[0]?.reasoningControl, {
    kind: "effort",
    options: ["minimal", "low", "medium", "high", "xhigh"],
    default: "medium",
  });
});
