import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  beginThreadInitialization,
  captureThreadInitializationWorkspace,
  claimThreadOwnership,
  completeThreadInitialization,
  consumeThreadNavigationIntent,
  ThreadOwnershipDirectory,
} from "./thread-ownership";

const owner = { apiUrl: "http://owner.test", projectId: "project-a" };
const localThreadId = "__LOCALID_draft";
const canonicalId = canonicalThreadId("canonical-thread-id");
const creationToken = "creation-operation-token";
const navigationIntent = {
  generation: 4,
  visibleThreadId: null,
};
const workspaceState = {
  activeDocumentId: "document-a",
  openDocumentIds: ["document-a"],
  pageByDocumentId: { "document-a": 8 },
};

test("draft initialization retry retains its creation token and route identity", () => {
  const draft = claimThreadOwnership(localThreadId, owner, null);
  assert.deepEqual(draft.lifecycle, { state: "draft" });

  const initializing = beginThreadInitialization(
    draft,
    creationToken,
    navigationIntent,
    "First title",
  );
  const retry = beginThreadInitialization(
    initializing,
    "discarded-retry-token",
    { ...navigationIntent, generation: 99 },
    "Retried title",
  );

  assert.deepEqual(retry, {
    ...owner,
    lifecycle: {
      creationToken,
      navigationIntent,
      state: "initializing",
      title: "First title",
      workspaceState: null,
    },
    localThreadId,
  });
});

test("initializing becomes ready without losing owner workspace or pending navigation", () => {
  const draft = claimThreadOwnership(localThreadId, owner, null);
  const initializing = beginThreadInitialization(
    draft,
    creationToken,
    navigationIntent,
    "Chat title",
  );
  const ready = completeThreadInitialization(
    captureThreadInitializationWorkspace(initializing, workspaceState),
    canonicalId,
  );

  assert.deepEqual(ready, {
    ...owner,
    lifecycle: {
      canonicalThreadId: canonicalId,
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
  const hydrated = claimThreadOwnership("remote-thread-id", owner, canonicalId);
  assert.equal(hydrated.lifecycle.state, "ready");
  if (hydrated.lifecycle.state !== "ready") return;
  assert.equal(hydrated.lifecycle.workspaceState, null);
  assert.equal(
    claimThreadOwnership("remote-thread-id", owner, canonicalId, hydrated),
    hydrated,
  );
  assert.throws(
    () =>
      claimThreadOwnership(
        "remote-thread-id",
        { ...owner, projectId: "project-b" },
        canonicalId,
        hydrated,
      ),
    /ownership cannot be changed/,
  );
});

test("ready transition binds the server-generated canonical identity", () => {
  const initializing = beginThreadInitialization(
    claimThreadOwnership(localThreadId, owner, null),
    creationToken,
    navigationIntent,
    "Chat title",
  );
  const ready = completeThreadInitialization(
    captureThreadInitializationWorkspace(initializing, workspaceState),
    canonicalThreadId("server-generated-thread-id"),
  );
  assert.equal(
    ready.lifecycle.state === "ready"
      ? ready.lifecycle.canonicalThreadId
      : null,
    "server-generated-thread-id",
  );
});

test("ownership claims cannot bypass the initializing-to-ready transition", () => {
  const initializing = beginThreadInitialization(
    claimThreadOwnership(localThreadId, owner, null),
    creationToken,
    navigationIntent,
    "Chat title",
  );
  assert.throws(
    () => claimThreadOwnership(localThreadId, owner, canonicalId, initializing),
    /must complete through the creation transition/,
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
  const ready = directory.claim("remote-thread-id", owner, canonicalId);

  lookupOperations = 0;
  const unchanged = directory.claim("remote-thread-id", owner, canonicalId);

  assert.equal(unchanged, ready);
  assert.equal(lookupOperations, 1);
  assert.equal(directory.get("remote-thread-id"), ready);
  assert.equal(directory.getCanonical(owner, canonicalId), ready);
});

test("directory promotion makes local and canonical keys resolve one ownership", () => {
  const directory = new ThreadOwnershipDirectory();
  const draft = directory.claim(localThreadId, owner, null);
  const initializing = beginThreadInitialization(
    draft,
    creationToken,
    navigationIntent,
    "Chat title",
  );
  directory.set(initializing);
  const ready = completeThreadInitialization(
    captureThreadInitializationWorkspace(initializing, workspaceState),
    canonicalId,
  );
  directory.set(ready);

  assert.equal(directory.get(localThreadId), ready);
  assert.equal(directory.getCanonical(owner, canonicalId), ready);

  const consumed = consumeThreadNavigationIntent(ready);
  directory.set(consumed);
  assert.equal(directory.getCanonical(owner, canonicalId), consumed);
});

test("directory rejects conflicting local claims without corrupting either index", () => {
  const directory = new ThreadOwnershipDirectory();
  const first = directory.claim("local-a", owner, canonicalId);
  assert.throws(
    () => directory.claim("local-without-draft", owner, canonicalId),
    /incompatible local owner/,
  );
  const secondInitializing = beginThreadInitialization(
    directory.claim("local-b", owner, null),
    creationToken,
    navigationIntent,
    "Conflicting title",
  );
  directory.set(secondInitializing);
  const conflictingReady = completeThreadInitialization(
    captureThreadInitializationWorkspace(secondInitializing, workspaceState),
    canonicalId,
  );

  assert.throws(
    () => directory.set(conflictingReady),
    /incompatible local owner/,
  );
  assert.equal(directory.getCanonical(owner, canonicalId), first);
  assert.equal(directory.get("local-b"), secondInitializing);
});

test("directory scopes canonical identity and removes both indexes on deletion and disposal", () => {
  const directory = new ThreadOwnershipDirectory();
  const otherOwner = {
    apiUrl: "http://other-owner.test",
    projectId: "project-b",
  };
  const first = directory.claim("local-a", owner, canonicalId);
  const second = directory.claim("local-b", otherOwner, canonicalId);

  assert.equal(directory.getCanonical(owner, canonicalId), first);
  assert.equal(directory.getCanonical(otherOwner, canonicalId), second);
  assert.equal(directory.findCanonical(canonicalId), null);
  assert.equal(directory.delete("local-a"), true);
  assert.equal(directory.get("local-a"), undefined);
  assert.equal(directory.getCanonical(owner, canonicalId), null);
  assert.equal(directory.getCanonical(otherOwner, canonicalId), second);
  assert.equal(directory.findCanonical(canonicalId), second);

  directory.clear();
  assert.equal(directory.size, 0);
  assert.equal(directory.getCanonical(otherOwner, canonicalId), null);
  assert.equal(directory.findCanonical(canonicalId), null);
});
