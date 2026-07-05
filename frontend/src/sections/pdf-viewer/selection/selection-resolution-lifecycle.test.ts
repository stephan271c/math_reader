import assert from "node:assert/strict";
import { test } from "node:test";

import type { SelectionDocumentIdentity } from "@/lib/selection-document-identity";
import {
  activeSelectionResolutionMatchesIdentity,
  cancelSelectionResolutionRequest,
  createSelectionResolutionLifecycle,
  releaseSelectionResolutionRequest,
  selectionResolutionRequestIsCurrent,
  startSelectionResolutionRequest,
} from "./selection-resolution-lifecycle";

function documentIdentity(
  viewerDocumentId: string,
  backendDocumentId: string | null,
): SelectionDocumentIdentity {
  return {
    backendDocumentId,
    viewerDocumentId,
  };
}

test("selection lifecycle keeps currentness tied to the active request owner", () => {
  const identity = documentIdentity("viewer-doc-1", "backend-doc-1");
  const controller = new AbortController();
  let lifecycle = createSelectionResolutionLifecycle();
  const started = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller,
    identity,
  });
  lifecycle = started.lifecycle;

  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, started.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    true,
  );
  assert.equal(
    activeSelectionResolutionMatchesIdentity(lifecycle, identity),
    true,
  );
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, started.request, {
      isSelectionDocumentOpen: () => false,
      latestApiUrl: "http://api.test",
    }),
    false,
  );
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, started.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.changed",
    }),
    false,
  );
});

test("selection lifecycle ignores stale release and cancel requests", () => {
  const firstIdentity = documentIdentity("viewer-doc-1", "backend-doc-1");
  const secondIdentity = documentIdentity("viewer-doc-2", "backend-doc-2");
  let lifecycle = createSelectionResolutionLifecycle();
  const first = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller: new AbortController(),
    identity: firstIdentity,
  });
  lifecycle = first.lifecycle;
  const second = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller: new AbortController(),
    identity: secondIdentity,
  });
  lifecycle = second.lifecycle;

  lifecycle = releaseSelectionResolutionRequest(lifecycle, first.request);
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, second.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    true,
  );

  lifecycle = cancelSelectionResolutionRequest(lifecycle, first.request);
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, second.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    true,
  );

  lifecycle = cancelSelectionResolutionRequest(lifecycle, second.request);
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, second.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    false,
  );
});

test("selection lifecycle gives a superseding request the only current owner path", () => {
  const firstIdentity = documentIdentity("viewer-doc-1", "backend-doc-1");
  const secondIdentity = documentIdentity("viewer-doc-2", "backend-doc-2");
  let lifecycle = createSelectionResolutionLifecycle();
  const first = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller: new AbortController(),
    identity: firstIdentity,
  });
  lifecycle = first.lifecycle;
  const second = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller: new AbortController(),
    identity: secondIdentity,
  });
  lifecycle = second.lifecycle;

  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, first.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    false,
  );
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, second.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    true,
  );
});

test("selection lifecycle requires the active owner token and controller before publishing", () => {
  const identity = documentIdentity("viewer-doc-1", "backend-doc-1");
  let lifecycle = createSelectionResolutionLifecycle();
  const started = startSelectionResolutionRequest(lifecycle, {
    apiUrl: "http://api.test",
    controller: new AbortController(),
    identity,
  });
  lifecycle = started.lifecycle;

  const forgedSameIdDifferentController = {
    ...started.request,
    controller: new AbortController(),
  };
  const forgedSameControllerDifferentId = {
    ...started.request,
    requestId: started.request.requestId + 1,
  };

  assert.equal(
    selectionResolutionRequestIsCurrent(
      lifecycle,
      forgedSameIdDifferentController,
      {
        isSelectionDocumentOpen: () => true,
        latestApiUrl: "http://api.test",
      },
    ),
    false,
  );
  assert.equal(
    selectionResolutionRequestIsCurrent(
      lifecycle,
      forgedSameControllerDifferentId,
      {
        isSelectionDocumentOpen: () => true,
        latestApiUrl: "http://api.test",
      },
    ),
    false,
  );

  lifecycle = releaseSelectionResolutionRequest(
    lifecycle,
    forgedSameIdDifferentController,
  );
  assert.equal(
    selectionResolutionRequestIsCurrent(lifecycle, started.request, {
      isSelectionDocumentOpen: () => true,
      latestApiUrl: "http://api.test",
    }),
    true,
  );
});
