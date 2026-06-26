import test from "node:test";
import assert from "node:assert/strict";

import {
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
  nextCitationDocumentIdsToLoad,
} from "@/lib/chat-citation-documents";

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

test("citation document loading skips loaded and in-flight document ids", () => {
  assert.deepEqual(
    nextCitationDocumentIdsToLoad(
      ["doc-1", "doc-2", "doc-3"],
      new Set(["doc-1"]),
      new Set(["doc-2"]),
    ),
    ["doc-3"],
  );
});

test("failed citation document loads can be marked loaded to prevent retries", () => {
  const loadedAfterFailure = new Set(["doc-failed"]);

  assert.deepEqual(
    nextCitationDocumentIdsToLoad(
      ["doc-failed", "doc-new"],
      loadedAfterFailure,
      new Set(),
    ),
    ["doc-new"],
  );
});
