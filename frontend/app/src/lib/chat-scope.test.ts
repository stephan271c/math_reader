import test from "node:test";
import assert from "node:assert/strict";
import type { Message } from "@langchain/langgraph-sdk";

import {
  buildConfigurableScope,
  buildSubmitPayload,
  buildThreadMetadata,
  parseDocumentIds,
  serializeDocumentIds,
} from "./chat-scope";

test("scope helpers keep project scope stable", () => {
  assert.deepEqual(parseDocumentIds("a,b,,c"), ["a", "b", "c"]);
  assert.equal(serializeDocumentIds(["a", "b", "a"]), "a,b");
  assert.deepEqual(buildConfigurableScope("project-1", []), {
    project_id: "project-1",
  });
  assert.deepEqual(buildConfigurableScope("project-1", ["doc-1"]), {
    project_id: "project-1",
    document_ids: ["doc-1"],
  });
});

test("thread metadata merges project scope without dropping existing keys", () => {
  assert.deepEqual(
    buildThreadMetadata({ graph_id: "pdf_chat" }, "project-1", ["doc-1"]),
    {
      graph_id: "pdf_chat",
      project_id: "project-1",
      document_ids: ["doc-1"],
    },
  );
});

test("submit payload includes selection only when present", () => {
  const message: Message = {
    id: "m1",
    type: "human",
    content: "Hello",
  };

  assert.deepEqual(buildSubmitPayload([message], null), {
    messages: [message],
  });
  assert.deepEqual(
    buildSubmitPayload([message], {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selected text",
    }),
    {
      messages: [message],
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      },
    },
  );
});
