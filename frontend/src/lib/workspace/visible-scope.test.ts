import assert from "node:assert/strict";
import test from "node:test";

import {
  sameVisibleWorkspaceScope,
  visibleWorkspaceScopeBelongsToCommand,
  type VisibleWorkspaceScope,
} from "./visible-scope";

const sourceScope: VisibleWorkspaceScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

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
