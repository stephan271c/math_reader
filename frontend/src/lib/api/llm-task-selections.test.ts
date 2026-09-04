import assert from "node:assert/strict";
import test from "node:test";

import {
  deleteLlmTaskSelection,
  updateLlmTaskSelection,
} from "@/lib/api/llm-task-selections";
import { captureFetchRequest, jsonResponse, withMockFetch } from "@/test/fetch";

test("task selection persists a symbolic provider and remote model pair", async () => {
  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      assert.equal(request.method, "PUT");
      assert.equal(
        request.url,
        "http://api.test/api/v1/llm/task-selections/statement_extraction",
      );
      assert.deepEqual(request.jsonBody, {
        providerSlug: "openai",
        remoteModelId: "gpt-5.2",
        reasoningEffort: "high",
      });
      return jsonResponse({
        taskKind: "statement_extraction",
        configured: true,
        available: true,
        providerSlug: "openai",
        remoteModelId: "gpt-5.2",
        providerDisplayName: "OpenAI",
        modelDisplayName: "GPT-5.2",
        reasoningEffort: "high",
      });
    },
    async () => {
      const selection = await updateLlmTaskSelection(
        "http://api.test",
        "statement_extraction",
        {
          providerSlug: "openai",
          remoteModelId: "gpt-5.2",
          reasoningEffort: "high",
        },
      );
      assert.equal(selection.providerSlug, "openai");
      assert.equal(selection.remoteModelId, "gpt-5.2");
    },
  );
});

test("task selection deletion restores inherited routing", async () => {
  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      assert.equal(request.method, "DELETE");
      assert.equal(
        request.url,
        "http://api.test/api/v1/llm/task-selections/title_generation",
      );
      assert.equal(request.bodyText, "");
      return new Response(null, { status: 204 });
    },
    async () => {
      await deleteLlmTaskSelection("http://api.test", "title_generation");
    },
  );
});
