import test from "node:test";
import assert from "node:assert/strict";
import type { Message } from "./chat-types";

import {
  buildHumanMessage,
  buildRunContext,
  buildSubmitPayload,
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
    currentPdfName: null,
    currentPdfDocumentId: null,
    agentModel: null,
    agentApiKey: null,
    agentProvider: null,
    agentBaseUrl: null,
    agentReasoningEffort: null,
  });
  assert.deepEqual(buildRunContext("project-1", ["doc-1"], null), {
    project_id: "project-1",
    document_ids: ["doc-1"],
    selection: null,
    currentPdfName: null,
    currentPdfDocumentId: null,
    agentModel: null,
    agentApiKey: null,
    agentProvider: null,
    agentBaseUrl: null,
    agentReasoningEffort: null,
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
      " Active Paper.pdf ",
      " doc-1 ",
      {
        agentModel: " openai:gpt-5.4 ",
        agentApiKey: " sk-test ",
        agentProvider: " openai ",
        agentBaseUrl: " https://api.openai.com/v1 ",
        agentReasoningEffort: "high",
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
      currentPdfName: "Active Paper.pdf",
      currentPdfDocumentId: "doc-1",
      agentModel: "openai:gpt-5.4",
      agentApiKey: "sk-test",
      agentProvider: "openai",
      agentBaseUrl: "https://api.openai.com/v1",
      agentReasoningEffort: "high",
    },
  );
});

test("submit payload contains only graph input", () => {
  const message: Message = {
    id: "m1",
    role: "user",
    parts: [{ type: "text", text: "Hello" }],
  };

  assert.deepEqual(buildSubmitPayload([message]), {
    messages: [message],
  });
});

test("human message includes sent selection metadata", () => {
  const message = buildHumanMessage("m1", "Explain this", {
    document_id: "doc-1",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });

  assert.deepEqual(message, {
    id: "m1",
    role: "user",
    parts: [{ type: "text", text: "Explain this" }],
    metadata: {
      backend_message_id: "m1",
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      },
    },
  });
});
