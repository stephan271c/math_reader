import test from "node:test";
import assert from "node:assert/strict";

import type {
  AssistantChatMessage,
  HumanChatMessage,
  SystemChatMessage,
} from "@/lib/chat/types";
import {
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
} from "@/sections/chat/citations/documents";

const assistantMessage = {
  id: "assistant-1",
  role: "assistant",
  parts: [],
  metadata: {
    citation_context: { current_pdf_document_id: " assistant-doc " },
  },
} satisfies AssistantChatMessage;

const userMessage = {
  id: "user-1",
  role: "user",
  parts: [],
  metadata: {
    citation_context: { current_pdf_document_id: "user-doc" },
  },
} satisfies HumanChatMessage;

const systemMessage = {
  id: "system-1",
  role: "system",
  parts: [],
  metadata: {
    citation_context: { current_pdf_document_id: "system-doc" },
  },
} satisfies SystemChatMessage;

test("citation document discovery accepts only assistant message context", () => {
  assert.deepEqual(
    citationDocumentIdsFromMessages([
      assistantMessage,
      userMessage,
      systemMessage,
    ]),
    ["assistant-doc"],
  );
});

test("citation document discovery trims, deduplicates, and sorts assistant ids", () => {
  const messages = [
    assistantMessage,
    {
      id: "assistant-2",
      role: "assistant",
      parts: [],
      metadata: {
        citation_context: { current_pdf_document_id: "z-doc" },
      },
    } satisfies AssistantChatMessage,
    {
      id: "assistant-3",
      role: "assistant",
      parts: [],
      metadata: {
        citation_context: { current_pdf_document_id: "assistant-doc" },
      },
    } satisfies AssistantChatMessage,
  ];

  assert.deepEqual(citationDocumentIdsFromMessages(messages), [
    "assistant-doc",
    "z-doc",
  ]);
});

test("citation document discovery ignores missing, null, and blank assistant context", () => {
  assert.deepEqual(
    citationDocumentIdsFromMessages([
      { role: "assistant" },
      { role: "assistant", metadata: null },
      { role: "assistant", metadata: { citation_context: null } },
      {
        role: "assistant",
        metadata: {
          citation_context: { current_pdf_document_id: null },
        },
      },
      {
        role: "assistant",
        metadata: {
          citation_context: { current_pdf_document_id: "   " },
        },
      },
    ]),
    [],
  );
});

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
