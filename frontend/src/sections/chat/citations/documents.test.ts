import test from "node:test";
import assert from "node:assert/strict";

import {
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
} from "@/sections/chat/citations/documents";

test("citation document id key is stable across repeated message objects", () => {
  const firstMessages = [
    {
      role: "assistant",
      metadata: {
        citation_context: { current_pdf_document_id: "doc-2" },
      },
    },
    {
      role: "assistant",
      metadata: {
        citation_context: { current_pdf_document_id: "doc-1" },
      },
    },
  ];
  const nextMessages = firstMessages.map((message) => ({ ...message }));

  assert.equal(
    citationDocumentIdsKey(citationDocumentIdsFromMessages(firstMessages)),
    citationDocumentIdsKey(citationDocumentIdsFromMessages(nextMessages)),
  );
  assert.deepEqual(citationDocumentIdsFromMessages(firstMessages), [
    "doc-1",
    "doc-2",
  ]);
});
