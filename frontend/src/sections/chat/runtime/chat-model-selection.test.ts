import assert from "node:assert/strict";
import test from "node:test";

import { withMockFetch, jsonResponse } from "@/test/fetch";
import {
  DEFAULT_CHAT_MODEL_KEY,
  loadChatModelCatalog,
} from "./chat-model-selection";

test("environment task default remains a null-route backend default", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/providers")) {
        return jsonResponse([
          {
            slug: "openai",
            display_name: "OpenAI",
            default_base_url: "https://api.openai.com/v1",
            supports_manual_models: false,
          },
        ]);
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
      if (request.url.endsWith("/connection")) return jsonResponse(null);
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    () => loadChatModelCatalog("http://api.test"),
  );

  assert.equal(catalog.defaultOptionKey, DEFAULT_CHAT_MODEL_KEY);
  assert.equal(catalog.options.length, 1);
  assert.equal(catalog.options[0]?.key, DEFAULT_CHAT_MODEL_KEY);
  assert.equal(catalog.options[0]?.route, null);
  assert.equal(catalog.options[0]?.available, true);
});

test("present catalog rows derive availability from provider connection state", async () => {
  const catalog = await withMockFetch(
    async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      if (request.url.endsWith("/llm/providers")) {
        return jsonResponse([
          {
            slug: "openai",
            display_name: "OpenAI",
            default_base_url: "https://api.openai.com/v1",
            supports_manual_models: false,
          },
        ]);
      }
      if (request.url.endsWith("/llm/task-selections")) return jsonResponse([]);
      if (request.url.endsWith("/connection")) {
        return jsonResponse({
          base_url_override: null,
          configured: true,
          enabled: true,
        });
      }
      if (request.url.endsWith("/models")) {
        return jsonResponse({
          models: [
            {
              remote_model_id: "catalog-model",
              display_name: "Catalog model",
              editable: false,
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
});
