import assert from "node:assert/strict";
import test from "node:test";

import { updateLlmTaskSelection } from "@/lib/api/llm-task-selections";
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
