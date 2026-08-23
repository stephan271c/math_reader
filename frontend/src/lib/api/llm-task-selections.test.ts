import assert from "node:assert/strict";
import test from "node:test";

import { updateLlmTaskAuthority } from "@/lib/api/llm-task-selections";
import { captureFetchRequest, jsonResponse, withMockFetch } from "@/test/fetch";

test("task authority command persists explicit environment mode", async () => {
  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      assert.equal(request.method, "PUT");
      assert.equal(
        request.url,
        "http://api.test/api/v1/llm/task-authorities/statement_extraction",
      );
      assert.deepEqual(request.jsonBody, { mode: "environment" });
      return jsonResponse({
        taskKind: "statement_extraction",
        source: "environment",
        configured: true,
        available: true,
        registrySelectionPresent: false,
        modelId: null,
        providerDisplayName: "openai",
        modelDisplayName: "extraction-model",
        remoteModelId: "extraction-model",
        reasoningEffort: null,
      });
    },
    async () => {
      const selection = await updateLlmTaskAuthority(
        "http://api.test",
        "statement_extraction",
        { mode: "environment" },
      );
      assert.equal(selection.source, "environment");
    },
  );
});
