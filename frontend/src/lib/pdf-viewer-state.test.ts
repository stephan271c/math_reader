import test from "node:test";
import assert from "node:assert/strict";

import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  hasOpenViewerDocument,
  matchingViewerDocumentIds,
  upsertViewerDocument,
  viewerDocumentIdMatches,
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

test("viewerDocumentIdMatches treats viewer ids and backend ids as equivalent", () => {
  const resolvedDocumentIds = new Map([["viewer-temp", "backend-doc"]]);

  assert.equal(
    viewerDocumentIdMatches("viewer-temp", "backend-doc", resolvedDocumentIds),
    true,
  );
  assert.equal(
    viewerDocumentIdMatches("backend-doc", "viewer-temp", resolvedDocumentIds),
    true,
  );
  assert.equal(
    viewerDocumentIdMatches("backend-doc", "other-doc", resolvedDocumentIds),
    false,
  );
});

test("hasOpenViewerDocument keeps backend selections valid for temporary open tabs", () => {
  const resolvedDocumentIds = new Map([["viewer-temp", "backend-doc"]]);

  assert.equal(
    hasOpenViewerDocument(["viewer-temp"], "backend-doc", resolvedDocumentIds),
    true,
  );
  assert.equal(
    hasOpenViewerDocument([], "backend-doc", resolvedDocumentIds),
    false,
  );
  assert.equal(
    hasOpenViewerDocument(["other-doc"], "backend-doc", resolvedDocumentIds),
    false,
  );
});

test("matchingViewerDocumentIds includes exact ids and temporary aliases", () => {
  const resolvedDocumentIds = new Map([
    ["viewer-temp", "backend-doc"],
    ["viewer-other", "other-doc"],
  ]);

  assert.deepEqual(
    matchingViewerDocumentIds(
      "backend-doc",
      ["backend-doc", "viewer-temp", "viewer-other"],
      resolvedDocumentIds,
    ),
    ["backend-doc", "viewer-temp"],
  );
  assert.deepEqual(
    matchingViewerDocumentIds(
      "viewer-temp",
      ["backend-doc", "viewer-temp", "viewer-other"],
      resolvedDocumentIds,
    ),
    ["backend-doc", "viewer-temp"],
  );
});
