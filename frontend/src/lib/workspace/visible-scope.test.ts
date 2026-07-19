import assert from "node:assert/strict";
import test from "node:test";

import {
  chatSubmissionCommandScope,
  chatSubmissionSourceScope,
  createChatSubmissionTarget,
  sameVisibleWorkspaceScope,
  visibleWorkspaceScopeBelongsToCommand,
  type VisibleWorkspaceScope,
} from "./visible-scope";

const sourceScope: VisibleWorkspaceScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

test("submission target preserves one existing-thread scope", () => {
  const target = createChatSubmissionTarget(sourceScope);

  assert.deepEqual(target, {
    kind: "existing-thread",
    scope: sourceScope,
  });
  assert.deepEqual(chatSubmissionSourceScope(target), sourceScope);
  assert.deepEqual(chatSubmissionCommandScope(target), sourceScope);
});

test("threadless submission target owns one stable proposed UUID", () => {
  const threadlessScope = { ...sourceScope, threadId: null };
  const target = createChatSubmissionTarget(threadlessScope);

  assert.equal(target.kind, "new-thread");
  if (target.kind !== "new-thread") return;
  assert.match(
    target.newThreadId,
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
  );
  const proposedThreadId = target.newThreadId;
  assert.equal(target.newThreadId, proposedThreadId);
  assert.deepEqual(chatSubmissionSourceScope(target), threadlessScope);
  assert.deepEqual(chatSubmissionCommandScope(target), {
    ...threadlessScope,
    threadId: proposedThreadId,
  });
});

test("sameVisibleWorkspaceScope requires exact API, project, and thread identity", () => {
  assert.equal(
    sameVisibleWorkspaceScope(sourceScope, { ...sourceScope }),
    true,
  );
  assert.equal(
    sameVisibleWorkspaceScope(sourceScope, {
      ...sourceScope,
      apiUrl: "http://other-api.test",
    }),
    false,
  );
  assert.equal(
    sameVisibleWorkspaceScope(sourceScope, {
      ...sourceScope,
      projectId: "project-2",
    }),
    false,
  );
  assert.equal(
    sameVisibleWorkspaceScope(sourceScope, {
      ...sourceScope,
      threadId: "thread-2",
    }),
    false,
  );
});

test("visibleWorkspaceScopeBelongsToCommand accepts only its source or created thread", () => {
  assert.equal(
    visibleWorkspaceScopeBelongsToCommand(sourceScope, sourceScope, null),
    true,
  );
  assert.equal(
    visibleWorkspaceScopeBelongsToCommand(
      { ...sourceScope, threadId: "thread-created" },
      sourceScope,
      "thread-created",
    ),
    true,
  );
  assert.equal(
    visibleWorkspaceScopeBelongsToCommand(
      { ...sourceScope, threadId: "thread-created" },
      sourceScope,
      null,
    ),
    false,
  );
  assert.equal(
    visibleWorkspaceScopeBelongsToCommand(
      { ...sourceScope, projectId: "project-2", threadId: "thread-created" },
      sourceScope,
      "thread-created",
    ),
    false,
  );
});
