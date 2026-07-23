import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { SessionChatRuntimeCleanupIndex } from "./session-chat-runtime";

const apiUrl = "http://api.test";
const projectId = "project-a";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");

test("exact-thread cleanup logs a detach failure and removes the registration", () => {
  const originalConsoleError = console.error;
  const reportedErrors: unknown[][] = [];
  console.error = (...args: unknown[]) => reportedErrors.push(args);
  try {
    const cleanup = new SessionChatRuntimeCleanupIndex();
    let detachCount = 0;
    const target = { apiUrl, projectId, threadId: threadA };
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
    const cleanup = new SessionChatRuntimeCleanupIndex();
    const detached: string[] = [];
    cleanup.register({ apiUrl, projectId, threadId: threadA }, () => {
      detached.push(threadA);
      throw new Error("project detach failed");
    });
    cleanup.register({ apiUrl, projectId, threadId: threadB }, () => {
      detached.push(threadB);
    });

    cleanup.detachProjectReaders({ apiUrl, projectId });
    cleanup.detachProjectReaders({ apiUrl, projectId });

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
