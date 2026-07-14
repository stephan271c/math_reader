import test from "node:test";
import assert from "node:assert/strict";

import { createPendingSelection } from "@/lib/chat/scope";
import {
  normalizedSelectionDocumentId,
  pendingSelectionMatchesDocument,
  selectionDocumentIdentitiesMatch,
  selectionDocumentIdentityForViewerId,
} from "@/lib/pdf/selection-document-identity";

const selectionPages = [
  {
    page_index: 0,
    rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
  },
];

test("normalizedSelectionDocumentId trims non-empty strings", () => {
  assert.equal(normalizedSelectionDocumentId(" doc-1 "), "doc-1");
  assert.equal(normalizedSelectionDocumentId(" \n\t "), null);
  assert.equal(normalizedSelectionDocumentId(null), null);
});

test("selection document identities match trimmed viewer ids", () => {
  assert.equal(
    selectionDocumentIdentitiesMatch(
      { backendDocumentId: null, viewerDocumentId: " viewer-1 " },
      { backendDocumentId: null, viewerDocumentId: "viewer-1" },
    ),
    true,
  );
});

test("empty backend ids do not match backend selections", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "backend-1",
      viewerDocumentId: "viewer-1",
    },
    pages: selectionPages,
    text: "Selected text",
  });

  assert.equal(
    pendingSelectionMatchesDocument(selection, {
      backendDocumentId: " \n\t ",
      viewerDocumentId: "other-viewer",
    }),
    false,
  );
});

test("viewer id match succeeds when backend id is null", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer",
      viewerDocumentId: " viewer-local ",
    },
    pages: selectionPages,
    text: "Selected text",
  });

  assert.equal(
    pendingSelectionMatchesDocument(selection, {
      backendDocumentId: null,
      viewerDocumentId: "viewer-local",
    }),
    true,
  );
});

test("backend id match succeeds for backend pending selections", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: " backend-1 ",
      viewerDocumentId: "viewer-1",
    },
    pages: selectionPages,
    text: "Selected text",
  });

  assert.equal(
    pendingSelectionMatchesDocument(selection, {
      backendDocumentId: "backend-1",
      viewerDocumentId: "other-viewer",
    }),
    true,
  );
});

test("unrelated viewer and backend identities do not match", () => {
  assert.equal(
    selectionDocumentIdentitiesMatch(
      { backendDocumentId: "backend-1", viewerDocumentId: "viewer-1" },
      { backendDocumentId: "backend-2", viewerDocumentId: "viewer-2" },
    ),
    false,
  );
});

test("selectionDocumentIdentityForViewerId uses normalized viewer id for lookup", () => {
  const lookupCalls: string[] = [];
  const identity = selectionDocumentIdentityForViewerId(" viewer-1 ", {
    backendDocumentIdForViewerId: (viewerDocumentId) => {
      lookupCalls.push(viewerDocumentId);
      return " backend-1 ";
    },
  });

  assert.deepEqual(lookupCalls, ["viewer-1"]);
  assert.deepEqual(identity, {
    backendDocumentId: "backend-1",
    viewerDocumentId: "viewer-1",
  });
});

test("selectionDocumentIdentityForViewerId returns nullable backend id", () => {
  assert.deepEqual(
    selectionDocumentIdentityForViewerId("viewer-local", {
      backendDocumentIdForViewerId: () => " \n\t ",
    }),
    {
      backendDocumentId: null,
      viewerDocumentId: "viewer-local",
    },
  );
});
