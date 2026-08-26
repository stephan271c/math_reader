import assert from "node:assert/strict";
import test from "node:test";

import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "./visible-scope";

const sourceScope: VisibleWorkspaceScope = {
  projectId: "project-1",
  threadId: "thread-1",
};

test("sameVisibleWorkspaceScope requires exact project and thread identity", () => {
  assert.equal(
    sameVisibleWorkspaceScope(sourceScope, { ...sourceScope }),
    true,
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
