import test from "node:test";
import assert from "node:assert/strict";

import { buildChatRunContextWithPdfDelta } from "./chat-pdf-context-delta";
import type { ChatRunContext } from "./chat-scope";

const baseContext: ChatRunContext = {
  project_id: "project-1",
  selection: null,
  currentPdfName: "Active Paper.pdf",
  currentPdfDocumentId: "doc-active",
  currentPdfPage: { document_id: "doc-active", page_index: 0, page_number: 1 },
  agentModel: null,
  agentApiKey: null,
  agentProvider: null,
  agentBaseUrl: null,
  agentReasoningEffort: null,
};

test("buildChatRunContextWithPdfDelta includes full PDF state on first send", () => {
  const delta = buildChatRunContextWithPdfDelta(baseContext, undefined);

  assert.equal(delta.context.currentPdfName, "Active Paper.pdf");
  assert.equal(delta.context.currentPdfDocumentId, "doc-active");
  assert.deepEqual(delta.context.currentPdfPage, {
    document_id: "doc-active",
    page_index: 0,
    page_number: 1,
  });
});

test("buildChatRunContextWithPdfDelta omits unchanged PDF fields", () => {
  const first = buildChatRunContextWithPdfDelta(baseContext, undefined);
  const second = buildChatRunContextWithPdfDelta(
    baseContext,
    first.nextSnapshot,
  );

  assert.equal(second.context.currentPdfName, undefined);
  assert.equal(second.context.currentPdfDocumentId, undefined);
  assert.equal(second.context.currentPdfPage, undefined);
});

test("buildChatRunContextWithPdfDelta sends page changes only", () => {
  const first = buildChatRunContextWithPdfDelta(baseContext, undefined);
  const second = buildChatRunContextWithPdfDelta(
    {
      ...baseContext,
      currentPdfPage: {
        document_id: "doc-active",
        page_index: 1,
        page_number: 2,
      },
    },
    first.nextSnapshot,
  );

  assert.equal(second.context.currentPdfName, undefined);
  assert.equal(second.context.currentPdfDocumentId, undefined);
  assert.deepEqual(second.context.currentPdfPage, {
    document_id: "doc-active",
    page_index: 1,
    page_number: 2,
  });
});

test("buildChatRunContextWithPdfDelta sends explicit clear once", () => {
  const first = buildChatRunContextWithPdfDelta(baseContext, undefined);
  const cleared = buildChatRunContextWithPdfDelta(
    {
      ...baseContext,
      currentPdfName: null,
      currentPdfDocumentId: null,
      currentPdfPage: null,
    },
    first.nextSnapshot,
  );
  const repeated = buildChatRunContextWithPdfDelta(
    {
      ...baseContext,
      currentPdfName: null,
      currentPdfDocumentId: null,
      currentPdfPage: null,
    },
    cleared.nextSnapshot,
  );

  assert.equal(cleared.context.currentPdfName, null);
  assert.equal(cleared.context.currentPdfDocumentId, null);
  assert.equal(cleared.context.currentPdfPage, null);
  assert.equal(repeated.context.currentPdfName, undefined);
  assert.equal(repeated.context.currentPdfDocumentId, undefined);
  assert.equal(repeated.context.currentPdfPage, undefined);
});

test("buildChatRunContextWithPdfDelta sends full state after tracking reset", () => {
  const first = buildChatRunContextWithPdfDelta(baseContext, undefined);
  const afterReset = buildChatRunContextWithPdfDelta(baseContext, null);

  assert.deepEqual(afterReset.nextSnapshot, first.nextSnapshot);
  assert.equal(afterReset.context.currentPdfName, "Active Paper.pdf");
  assert.equal(afterReset.context.currentPdfDocumentId, "doc-active");
  assert.deepEqual(afterReset.context.currentPdfPage, {
    document_id: "doc-active",
    page_index: 0,
    page_number: 1,
  });
});
