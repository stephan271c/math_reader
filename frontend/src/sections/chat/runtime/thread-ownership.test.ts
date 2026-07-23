import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  beginThreadInitialization,
  claimThreadOwnership,
  completeThreadInitialization,
  consumeThreadNavigationIntent,
  ThreadOwnershipDirectory,
} from "./thread-ownership";

const owner = { apiUrl: "http://owner.test", projectId: "project-a" };
const localThreadId = "__LOCALID_draft";
const candidate = canonicalThreadId("candidate-thread-id");
const navigationIntent = {
  generation: 4,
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
    navigationIntent,
    "First title",
  );
  const retry = beginThreadInitialization(
    initializing,
    canonicalThreadId("discarded-retry-candidate"),
    { ...navigationIntent, generation: 99 },
    "Retried title",
  );

  assert.deepEqual(retry, {
    ...owner,
    lifecycle: {
      candidateRemoteId: candidate,
      navigationIntent,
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
    navigationIntent,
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
      pendingNavigationIntent: navigationIntent,
      state: "ready",
      workspaceState,
    },
    localThreadId,
  });

  const settled = consumeThreadNavigationIntent(ready);
  assert.deepEqual(settled, {
    ...ready,
    lifecycle: { ...ready.lifecycle, pendingNavigationIntent: null },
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
    navigationIntent,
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
    navigationIntent,
    "Chat title",
  );
  assert.throws(
    () => claimThreadOwnership(localThreadId, owner, candidate, initializing),
    /must complete through their candidate ID/,
  );
});

test("canonical ownership lookup performs one indexed operation for a large directory", () => {
  let lookupOperations = 0;
  const directory = new ThreadOwnershipDirectory({
    onCanonicalLookup: () => {
      lookupOperations += 1;
    },
  });
  for (let index = 0; index < 2_000; index += 1) {
    const canonicalId = canonicalThreadId(`canonical-thread-${index}`);
    directory.claim(canonicalId, owner, canonicalId);
  }

  lookupOperations = 0;
  const target = directory.getCanonical(
    owner,
    canonicalThreadId("canonical-thread-1999"),
  );

  assert.equal(target?.localThreadId, "canonical-thread-1999");
  assert.equal(lookupOperations, 1);
});

test("unchanged ready claims preserve the ownership and both indexes", () => {
  let lookupOperations = 0;
  const directory = new ThreadOwnershipDirectory({
    onCanonicalLookup: () => {
      lookupOperations += 1;
    },
  });
  const ready = directory.claim("remote-thread-id", owner, candidate);

  lookupOperations = 0;
  const unchanged = directory.claim("remote-thread-id", owner, candidate);

  assert.equal(unchanged, ready);
  assert.equal(lookupOperations, 1);
  assert.equal(directory.get("remote-thread-id"), ready);
  assert.equal(directory.getCanonical(owner, candidate), ready);
});

test("directory promotion makes local and canonical keys resolve one ownership", () => {
  const directory = new ThreadOwnershipDirectory();
  const draft = directory.claim(localThreadId, owner, null);
  const initializing = beginThreadInitialization(
    draft,
    candidate,
    navigationIntent,
    "Chat title",
  );
  directory.set(initializing);
  const ready = completeThreadInitialization(
    initializing,
    candidate,
    workspaceState,
  );
  directory.set(ready);

  assert.equal(directory.get(localThreadId), ready);
  assert.equal(directory.getCanonical(owner, candidate), ready);

  const consumed = consumeThreadNavigationIntent(ready);
  directory.set(consumed);
  assert.equal(directory.getCanonical(owner, candidate), consumed);
});

test("directory rejects conflicting local claims without corrupting either index", () => {
  const directory = new ThreadOwnershipDirectory();
  const first = directory.claim("local-a", owner, candidate);
  assert.throws(
    () => directory.claim("local-without-draft", owner, candidate),
    /incompatible local owner/,
  );
  const secondInitializing = beginThreadInitialization(
    directory.claim("local-b", owner, null),
    candidate,
    navigationIntent,
    "Conflicting title",
  );
  directory.set(secondInitializing);
  const conflictingReady = completeThreadInitialization(
    secondInitializing,
    candidate,
    workspaceState,
  );

  assert.throws(
    () => directory.set(conflictingReady),
    /incompatible local owner/,
  );
  assert.equal(directory.getCanonical(owner, candidate), first);
  assert.equal(directory.get("local-b"), secondInitializing);
});

test("directory scopes canonical identity and removes both indexes on deletion and disposal", () => {
  const directory = new ThreadOwnershipDirectory();
  const otherOwner = {
    apiUrl: "http://other-owner.test",
    projectId: "project-b",
  };
  const first = directory.claim("local-a", owner, candidate);
  const second = directory.claim("local-b", otherOwner, candidate);

  assert.equal(directory.getCanonical(owner, candidate), first);
  assert.equal(directory.getCanonical(otherOwner, candidate), second);
  assert.equal(directory.findCanonical(candidate), null);
  assert.equal(directory.delete("local-a"), true);
  assert.equal(directory.get("local-a"), undefined);
  assert.equal(directory.getCanonical(owner, candidate), null);
  assert.equal(directory.getCanonical(otherOwner, candidate), second);
  assert.equal(directory.findCanonical(candidate), second);

  directory.clear();
  assert.equal(directory.size, 0);
  assert.equal(directory.getCanonical(otherOwner, candidate), null);
  assert.equal(directory.findCanonical(candidate), null);
});
