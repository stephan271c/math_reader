import test from "node:test";
import assert from "node:assert/strict";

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
  assert.deepEqual(buildSubmitPayload([{ id: "m1" }], null), {
    messages: [{ id: "m1" }],
  });
  assert.deepEqual(
    buildSubmitPayload([{ id: "m1" }], {
      document_id: "doc-1",
      page_index: 0,
      rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }],
      text: "Selected text",
    }),
    {
      messages: [{ id: "m1" }],
      selection: {
        document_id: "doc-1",
        page_index: 0,
        rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }],
        text: "Selected text",
      },
    },
  );
});
