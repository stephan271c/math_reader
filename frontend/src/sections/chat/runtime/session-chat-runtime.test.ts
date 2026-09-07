import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { chatDraftStore } from "@/lib/chat/drafts";
import { SessionCleanupRegistry } from "./session-chat-runtime";

const projectId = "project-a";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");
const threadC = canonicalThreadId("33333333-3333-4333-8333-333333333333");

test("thread cleanup removes only its reader and draft within the owning project", (t) => {
  const cleanup = new SessionCleanupRegistry();
  const detached: string[] = [];
  const otherProjectId = "other-project";
  const scopes = [threadA, threadB, threadC].map((draftId) => ({
    projectId,
    draftId,
  }));
  const otherScope = { projectId: otherProjectId, draftId: threadB };
  t.after(() => {
    cleanup.detachProjectReaders({ projectId });
    cleanup.detachProjectReaders({ projectId: otherProjectId });
  });
  for (const scope of [...scopes, otherScope]) {
    chatDraftStore.setPrompt(
      scope,
      `Draft for ${scope.projectId}/${scope.draftId}`,
    );
  }
  cleanup.register({ projectId, threadId: threadA }, () => {
    detached.push(threadA);
  });
  cleanup.register({ projectId, threadId: threadB }, () => {
    detached.push(threadB);
  });
  cleanup.register({ projectId, threadId: threadC }, () => {
    detached.push(threadC);
  });
  cleanup.register({ projectId: otherProjectId, threadId: threadB }, () => {
    detached.push("other-project-reader");
  });

  cleanup.detachThreadReader({ projectId, threadId: threadB });

  assert.deepEqual(detached, [threadB]);
  assert.deepEqual(
    scopes.map((scope) => chatDraftStore.getSnapshot(scope).prompt),
    [
      `Draft for ${projectId}/${threadA}`,
      "",
      `Draft for ${projectId}/${threadC}`,
    ],
  );
  assert.equal(
    chatDraftStore.getSnapshot(otherScope).prompt,
    `Draft for ${otherProjectId}/${threadB}`,
  );
  cleanup.detachProjectReaders({ projectId });
  assert.deepEqual(detached, [threadB, threadA, threadC]);
  assert.deepEqual(
    scopes.map((scope) => chatDraftStore.getSnapshot(scope).prompt),
    ["", "", ""],
  );
  assert.equal(
    chatDraftStore.getSnapshot(otherScope).prompt,
    `Draft for ${otherProjectId}/${threadB}`,
  );
});

test("replacement registration remains current under the same key", () => {
  const cleanup = new SessionCleanupRegistry();
  const detached: string[] = [];
  const target = { projectId, threadId: threadA };
  const unregisterStale = cleanup.register(target, () => {
    detached.push("stale");
  });
  cleanup.register(target, () => {
    detached.push("current");
  });

  unregisterStale();
  cleanup.detachThreadReader(target);
  cleanup.detachThreadReader(target);

  assert.deepEqual(detached, ["current"]);
});

test("exact-thread cleanup logs a detach failure and removes the registration", () => {
  const originalConsoleError = console.error;
  const reportedErrors: unknown[][] = [];
  console.error = (...args: unknown[]) => reportedErrors.push(args);
  try {
    const cleanup = new SessionCleanupRegistry();
    let detachCount = 0;
    const target = { projectId, threadId: threadA };
    cleanup.register(target, () => {
      detachCount += 1;
      throw new Error("thread detach failed");
    });

    cleanup.detachThreadReader(target);
    cleanup.detachThreadReader(target);

    assert.equal(detachCount, 1);
    assert.equal(reportedErrors.length, 1);
    assert.equal(
      reportedErrors[0]?.[0],
      "Failed to detach the deleted chat thread reader",
    );
  } finally {
    console.error = originalConsoleError;
  }
});

test("project cleanup continues after a failure and removes every registration", () => {
  const originalConsoleError = console.error;
  const reportedErrors: unknown[][] = [];
  console.error = (...args: unknown[]) => reportedErrors.push(args);
  try {
    const cleanup = new SessionCleanupRegistry();
    const detached: string[] = [];
    cleanup.register({ projectId, threadId: threadA }, () => {
      detached.push(threadA);
      throw new Error("project detach failed");
    });
    cleanup.register({ projectId, threadId: threadB }, () => {
      detached.push(threadB);
    });

    cleanup.detachProjectReaders({ projectId });
    cleanup.detachProjectReaders({ projectId });

    assert.deepEqual(detached, [threadA, threadB]);
    assert.equal(reportedErrors.length, 1);
    assert.equal(
      reportedErrors[0]?.[0],
      "Failed to detach a deleted project chat reader",
    );
  } finally {
    console.error = originalConsoleError;
  }
});
