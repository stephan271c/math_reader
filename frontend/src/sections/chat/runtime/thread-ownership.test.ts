import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "./canonical-thread-id";
import {
  beginThreadInitialization,
  claimThreadOwnership,
  completeThreadInitialization,
  consumeThreadNavigationOrigin,
} from "./thread-ownership";

const owner = { apiUrl: "http://owner.test", projectId: "project-a" };
const localThreadId = "__LOCALID_draft";
const candidate = canonicalThreadId("candidate-thread-id");
const routeOrigin = {
  ...owner,
  generation: 4,
  localThreadId,
  visibleThreadId: null,
};
const workspaceState = {
  activeDocumentId: "document-a",
  openDocumentIds: ["document-a"],
  pageByDocumentId: { "document-a": 8 },
};

test("draft initialization retry retains candidate owner and route identity", () => {
  const draft = claimThreadOwnership(localThreadId, owner, null);
  assert.deepEqual(draft.lifecycle, { state: "draft" });

  const initializing = beginThreadInitialization(
    draft,
    candidate,
    routeOrigin,
    "First title",
  );
  const retry = beginThreadInitialization(
    initializing,
    canonicalThreadId("discarded-retry-candidate"),
    { ...routeOrigin, generation: 99 },
    "Retried title",
  );

  assert.deepEqual(retry, {
    ...owner,
    lifecycle: {
      candidateRemoteId: candidate,
      routeOrigin,
      state: "initializing",
      title: "Retried title",
    },
    localThreadId,
  });
});

test("initializing becomes ready without losing owner workspace or pending navigation", () => {
  const draft = claimThreadOwnership(localThreadId, owner, null);
  const initializing = beginThreadInitialization(
    draft,
    candidate,
    routeOrigin,
    "Chat title",
  );
  const ready = completeThreadInitialization(
    initializing,
    candidate,
    workspaceState,
  );

  assert.deepEqual(ready, {
    ...owner,
    lifecycle: {
      canonicalThreadId: candidate,
      pendingNavigationOrigin: routeOrigin,
      state: "ready",
      workspaceState,
    },
    localThreadId,
  });

  const settled = consumeThreadNavigationOrigin(ready);
  assert.deepEqual(settled, {
    ...ready,
    lifecycle: { ...ready.lifecycle, pendingNavigationOrigin: null },
  });
});

test("ready ownership refresh is identical-owner only and hydrated workspace may be absent", () => {
  const hydrated = claimThreadOwnership("remote-thread-id", owner, candidate);
  assert.equal(hydrated.lifecycle.state, "ready");
  if (hydrated.lifecycle.state !== "ready") return;
  assert.equal(hydrated.lifecycle.workspaceState, null);
  assert.equal(
    claimThreadOwnership("remote-thread-id", owner, candidate, hydrated),
    hydrated,
  );
  assert.throws(
    () =>
      claimThreadOwnership(
        "remote-thread-id",
        { ...owner, projectId: "project-b" },
        candidate,
        hydrated,
      ),
    /ownership cannot be changed/,
  );
});

test("ready transition rejects a backend ID different from its retry candidate", () => {
  const initializing = beginThreadInitialization(
    claimThreadOwnership(localThreadId, owner, null),
    candidate,
    routeOrigin,
    "Chat title",
  );
  assert.throws(
    () =>
      completeThreadInitialization(
        initializing,
        canonicalThreadId("different-thread-id"),
        workspaceState,
      ),
    /unexpected ID/,
  );
});

test("ownership claims cannot bypass the initializing-to-ready transition", () => {
  const initializing = beginThreadInitialization(
    claimThreadOwnership(localThreadId, owner, null),
    candidate,
    routeOrigin,
    "Chat title",
  );
  assert.throws(
    () => claimThreadOwnership(localThreadId, owner, candidate, initializing),
    /must complete through their candidate ID/,
  );
});
