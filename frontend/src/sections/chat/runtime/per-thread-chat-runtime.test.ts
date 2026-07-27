import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { createPdfChatMessage } from "./per-thread-chat-runtime";

test("message creation binds edit identity only to a canonical source", () => {
  const created = createPdfChatMessage({
    content: [{ type: "text", text: "Edited question" }],
    createdAt: new Date(),
    metadata: { custom: {} },
    parentId: null,
    role: "user",
    runConfig: undefined,
    sourceId: " canonical-user ",
  });

  assert.deepEqual(created.parts, [{ type: "text", text: "Edited question" }]);
  assert.deepEqual(created.metadata, {
    backend_message_id: "canonical-user",
    edit_target_message_id: "canonical-user",
  });
});

test("message creation carries captured selections without inventing identity", () => {
  const selections = [
    { document_id: "document-a", pages: [], text: "Selected text" },
  ];
  const created = createPdfChatMessage({
    content: [{ type: "text", text: "Question" }],
    createdAt: new Date(),
    metadata: { custom: {} },
    parentId: null,
    role: "user",
    runConfig: {
      custom: {
        mathReader: {
          selections,
          settings: {},
          workspaceState: {
            activeDocumentId: null,
            openDocumentIds: [],
            pageByDocumentId: {},
          },
        },
      },
    },
    sourceId: null,
  });

  assert.deepEqual(created.metadata, { selections });
});
