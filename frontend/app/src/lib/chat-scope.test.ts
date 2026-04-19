import test from "node:test";
import assert from "node:assert/strict";
import type { Message } from "@langchain/langgraph-sdk";

import {
  buildRunContext,
  buildSubmitPayload,
  buildThreadMetadata,
  parseDocumentIds,
  serializeDocumentIds,
} from "./chat-scope";

test("scope helpers keep project scope stable", () => {
  assert.deepEqual(parseDocumentIds("a,b,,c"), ["a", "b", "c"]);
  assert.equal(serializeDocumentIds(["a", "b", "a"]), "a,b");
  assert.deepEqual(buildRunContext("project-1", [], null), {
    project_id: "project-1",
    document_ids: [],
    selection: null,
    agentModel: null,
    agentApiKey: null,
    agentBaseUrl: null,
  });
  assert.deepEqual(buildRunContext("project-1", ["doc-1"], null), {
    project_id: "project-1",
    document_ids: ["doc-1"],
    selection: null,
    agentModel: null,
    agentApiKey: null,
    agentBaseUrl: null,
  });
});

test("run context includes transient selection and model settings", () => {
  assert.deepEqual(
    buildRunContext(
      "project-1",
      ["doc-1"],
      {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      },
      {
        agentModel: " openai:gpt-5.4 ",
        agentApiKey: " sk-test ",
        agentBaseUrl: " ",
      },
    ),
    {
      project_id: "project-1",
      document_ids: ["doc-1"],
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      },
      agentModel: "openai:gpt-5.4",
      agentApiKey: "sk-test",
      agentBaseUrl: null,
    },
  );
});

test("run context normalizes quoted provider endpoint URLs", () => {
  assert.deepEqual(
    buildRunContext("project-1", ["doc-1"], null, {
      agentModel: " model ",
      agentApiKey: " key ",
      agentBaseUrl: '"https://openrouter.ai/api/v1/chat/completions"',
    }),
    {
      project_id: "project-1",
      document_ids: ["doc-1"],
      selection: null,
      agentModel: "model",
      agentApiKey: "key",
      agentBaseUrl: "https://openrouter.ai/api/v1",
    },
  );
});

test("thread metadata preserves only durable project scope", () => {
  assert.deepEqual(
    buildThreadMetadata({ graph_id: "pdf_chat" }, "project-1", ["doc-1"]),
    {
      graph_id: "pdf_chat",
      project_id: "project-1",
      document_ids: ["doc-1"],
    },
  );
});

test("submit payload contains only graph input", () => {
  const message: Message = {
    id: "m1",
    type: "human",
    content: "Hello",
  };

  assert.deepEqual(buildSubmitPayload([message]), {
    messages: [message],
  });
});
