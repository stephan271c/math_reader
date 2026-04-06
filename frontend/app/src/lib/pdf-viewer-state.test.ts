import test from "node:test";
import assert from "node:assert/strict";

import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  upsertViewerDocument,
} from "@/lib/pdf-viewer-state";

test("applyViewerDocumentOrder keeps unique document ids in tab order", () => {
  const state = applyViewerDocumentOrder(createViewerState(), [
    "doc-1",
    "doc-2",
    "doc-1",
  ]);

  assert.deepEqual(state.openDocumentIds, ["doc-1", "doc-2"]);
});

test("applyViewerClosedDocument removes closed documents and clears active document", () => {
  const initial = applyViewerActiveDocument(
    upsertViewerDocument(
      applyViewerDocumentOrder(createViewerState(), ["doc-1", "doc-2"]),
      {
        id: "doc-2",
        name: "Paper",
        status: "loaded",
        error: null,
      },
    ),
    "doc-2",
  );

  const next = applyViewerClosedDocument(initial, "doc-2");

  assert.deepEqual(next.openDocumentIds, ["doc-1"]);
  assert.equal(next.activeDocumentId, null);
  assert.equal(next.documents["doc-2"], undefined);
});
