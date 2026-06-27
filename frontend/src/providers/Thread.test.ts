import test from "node:test";
import assert from "node:assert/strict";

import type { ChatThread } from "@/lib/chat-types";
import {
  createInitialThreadState,
  initialDataMatchesThreadSeed,
  threadReducer,
} from "@/providers/Thread";
import type { ProjectOwnershipToken } from "@/providers/project-transition";

const now = "2026-06-22T12:00:00.000Z";

function projectToken(
  projectId: string,
  revision: number,
): ProjectOwnershipToken {
  return { projectId, revision };
}

function threadFixture(id: string, projectId: string, title = id): ChatThread {
  return {
    created_at: now,
    id,
    preview: title,
    project_id: projectId,
    title,
    updated_at: now,
  };
}

test("thread reducer accepts the current project initial load", () => {
  const token = projectToken("project-1", 1);
  const thread = threadFixture("thread-1", "project-1");
  const loading = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: token,
      loading: false,
      threads: [],
    },
    { type: "loadStarted", projectId: "project-1", projectToken: token },
  );
  const loaded = threadReducer(loading, {
    type: "loaded",
    projectId: "project-1",
    projectToken: token,
    threads: [thread],
  });

  assert.equal(loading.loading, true);
  assert.equal(loaded.loading, false);
  assert.deepEqual(loaded.threads, [thread]);
});

test("seeded initial thread data aligns with the current project token", () => {
  const token = projectToken("project-1", 1);
  const thread = threadFixture("thread-1", "project-1");
  const initialData = {
    activeProjectId: "project-1",
    apiUrl: "api-a",
    assistantId: "assistant",
    hasProjectIdQuery: true,
    projects: [{ id: "project-1", name: "Project 1" }],
    requestedProjectId: "project-1",
    threads: [thread],
  };

  assert.equal(
    initialDataMatchesThreadSeed(initialData, "api-a", "project-1"),
    true,
  );
  assert.deepEqual(
    createInitialThreadState({
      apiUrl: "api-a",
      initialData,
      initialProjectToken: token,
      projectId: "project-1",
    }),
    {
      activeProjectId: "project-1",
      activeProjectToken: token,
      loading: false,
      threads: [thread],
    },
  );
});

test("thread reducer accepts same-source load refreshes", () => {
  const token = projectToken("project-1", 1);
  const existingThread = threadFixture("thread-1", "project-1");
  const refreshedThread = threadFixture("thread-2", "project-1");
  const loading = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: token,
      loading: false,
      threads: [existingThread],
    },
    { type: "loadStarted", projectId: "project-1", projectToken: token },
  );
  const refreshed = threadReducer(loading, {
    type: "loaded",
    projectId: "project-1",
    projectToken: token,
    threads: [refreshedThread],
  });

  assert.equal(loading.loading, true);
  assert.deepEqual(refreshed.threads, [refreshedThread]);
});

test("thread reducer ignores stale load starts from an inactive project", () => {
  const projectOneToken = projectToken("project-1", 1);
  const projectTwoToken = projectToken("project-2", 2);
  const activeProjectState = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: projectOneToken,
      loading: false,
      threads: [threadFixture("thread-1", "project-1")],
    },
    {
      type: "activeProjectChanged",
      projectId: "project-2",
      projectToken: projectTwoToken,
    },
  );
  const afterStaleLoad = threadReducer(activeProjectState, {
    type: "loadStarted",
    projectId: "project-1",
    projectToken: projectOneToken,
  });

  assert.equal(afterStaleLoad.activeProjectId, "project-2");
  assert.equal(afterStaleLoad.loading, false);
  assert.deepEqual(afterStaleLoad.threads, []);
});

test("thread reducer can force reset when backing source changes for the same project", () => {
  const oldSourceToken = projectToken("project-1", 1);
  const nextSourceToken = projectToken("project-1", 2);
  const sameProjectThread = threadFixture("thread-1", "project-1");
  const reset = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: oldSourceToken,
      loading: true,
      threads: [sameProjectThread],
    },
    {
      type: "activeProjectChanged",
      projectId: "project-1",
      projectToken: nextSourceToken,
      force: true,
    },
  );

  assert.equal(reset.activeProjectId, "project-1");
  assert.deepEqual(reset.activeProjectToken, nextSourceToken);
  assert.equal(reset.loading, false);
  assert.deepEqual(reset.threads, []);
});

test("thread reducer rejects old same-project load results after source ownership changes", () => {
  const oldSourceToken = projectToken("project-1", 1);
  const nextSourceToken = projectToken("project-1", 2);
  const loadingOldSource = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: oldSourceToken,
      loading: false,
      threads: [],
    },
    {
      type: "loadStarted",
      projectId: "project-1",
      projectToken: oldSourceToken,
    },
  );
  const resetForNextSource = threadReducer(loadingOldSource, {
    type: "activeProjectChanged",
    projectId: "project-1",
    projectToken: nextSourceToken,
    force: true,
  });
  const nextSourceLoading = threadReducer(resetForNextSource, {
    type: "loadStarted",
    projectId: "project-1",
    projectToken: nextSourceToken,
  });
  const staleLoaded = threadReducer(nextSourceLoading, {
    type: "loaded",
    projectId: "project-1",
    projectToken: oldSourceToken,
    threads: [threadFixture("old-source-thread", "project-1")],
  });

  assert.equal(staleLoaded, nextSourceLoading);
  assert.equal(staleLoaded.loading, true);
  assert.deepEqual(staleLoaded.threads, []);
});

test("thread reducer rejects old same-project load failures after source ownership changes", () => {
  const oldSourceToken = projectToken("project-1", 1);
  const nextSourceToken = projectToken("project-1", 2);
  const resetForNextSource = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: oldSourceToken,
      loading: true,
      threads: [],
    },
    {
      type: "activeProjectChanged",
      projectId: "project-1",
      projectToken: nextSourceToken,
      force: true,
    },
  );
  const nextSourceLoading = threadReducer(resetForNextSource, {
    type: "loadStarted",
    projectId: "project-1",
    projectToken: nextSourceToken,
  });
  const staleFailure = threadReducer(nextSourceLoading, {
    type: "loadFailed",
    projectId: "project-1",
    projectToken: oldSourceToken,
  });

  assert.equal(staleFailure, nextSourceLoading);
  assert.equal(staleFailure.loading, true);
});

test("thread reducer ignores stale upserts from an inactive project", () => {
  const projectTwoThread = threadFixture("thread-2", "project-2");
  const activeProjectState = {
    activeProjectId: "project-2",
    activeProjectToken: projectToken("project-2", 2),
    loading: false,
    threads: [projectTwoThread],
  };
  const afterStaleUpsert = threadReducer(activeProjectState, {
    type: "upsertThreadAtTop",
    projectId: "project-1",
    projectToken: projectToken("project-1", 1),
    thread: threadFixture("thread-1", "project-1"),
  });

  assert.deepEqual(afterStaleUpsert.threads, [projectTwoThread]);
});

test("thread reducer rejects stale same-project list mutations after ownership changes", () => {
  const oldSourceToken = projectToken("project-1", 1);
  const nextSourceToken = projectToken("project-1", 2);
  const existingThread = threadFixture("thread-1", "project-1");
  const currentState = {
    activeProjectId: "project-1",
    activeProjectToken: nextSourceToken,
    loading: false,
    threads: [existingThread],
  };

  const staleUpsert = threadReducer(currentState, {
    type: "upsertThreadAtTop",
    projectId: "project-1",
    projectToken: oldSourceToken,
    thread: threadFixture("old-source-thread", "project-1"),
  });
  const staleRemove = threadReducer(currentState, {
    type: "removeThread",
    projectId: "project-1",
    projectToken: oldSourceToken,
    threadId: "thread-1",
  });

  assert.equal(staleUpsert, currentState);
  assert.equal(staleRemove, currentState);
  assert.deepEqual(currentState.threads, [existingThread]);
});

test("thread reducer accepts same-token list mutations before transition reset", () => {
  const token = projectToken("project-1", 2);
  const existingThread = threadFixture("thread-1", "project-1");
  const newThread = threadFixture("thread-2", "project-1");
  const currentState = {
    activeProjectId: "project-1",
    activeProjectToken: token,
    loading: false,
    threads: [existingThread],
  };

  const upserted = threadReducer(currentState, {
    type: "upsertThreadAtTop",
    projectId: "project-1",
    projectToken: token,
    thread: newThread,
  });
  const removed = threadReducer(upserted, {
    type: "removeThread",
    projectId: "project-1",
    projectToken: token,
    threadId: "thread-1",
  });

  assert.deepEqual(upserted.threads, [newThread, existingThread]);
  assert.deepEqual(removed.threads, [newThread]);
});

test("thread reducer resets state through project transition ownership", () => {
  const oldProjectToken = projectToken("project-1", 1);
  const nextProjectToken = projectToken("project-2", 2);
  const reset = threadReducer(
    {
      activeProjectId: "project-1",
      activeProjectToken: oldProjectToken,
      loading: true,
      threads: [threadFixture("thread-1", "project-1")],
    },
    {
      type: "activeProjectChanged",
      projectId: "project-2",
      projectToken: nextProjectToken,
    },
  );

  assert.equal(reset.activeProjectId, "project-2");
  assert.deepEqual(reset.activeProjectToken, nextProjectToken);
  assert.equal(reset.loading, false);
  assert.deepEqual(reset.threads, []);
});

test("thread reducer rejects project transition ownership mismatches", () => {
  const token = projectToken("project-1", 1);
  const currentState = {
    activeProjectId: "project-1",
    activeProjectToken: token,
    loading: true,
    threads: [threadFixture("thread-1", "project-1")],
  };
  const mismatchedReset = threadReducer(currentState, {
    type: "activeProjectChanged",
    projectId: "project-2",
    projectToken: token,
  });

  assert.equal(mismatchedReset, currentState);
});

test("thread reducer accepts consistent empty project resets", () => {
  const currentState = {
    activeProjectId: "project-1",
    activeProjectToken: projectToken("project-1", 1),
    loading: true,
    threads: [threadFixture("thread-1", "project-1")],
  };
  const emptyToken = projectToken("", 2);
  const reset = threadReducer(currentState, {
    type: "activeProjectChanged",
    projectId: "",
    projectToken: emptyToken,
  });

  assert.equal(reset.activeProjectId, "");
  assert.deepEqual(reset.activeProjectToken, emptyToken);
  assert.equal(reset.loading, false);
  assert.deepEqual(reset.threads, []);
});

test("thread reducer rejects loaded thread data for empty project ownership", () => {
  const emptyToken = projectToken("", 1);
  const loadingEmptyProject = {
    activeProjectId: "",
    activeProjectToken: emptyToken,
    loading: true,
    threads: [],
  };

  const loadedWithData = threadReducer(loadingEmptyProject, {
    type: "loaded",
    projectId: "",
    projectToken: emptyToken,
    threads: [threadFixture("thread-1", "project-1")],
  });
  const loadedEmpty = threadReducer(loadingEmptyProject, {
    type: "loaded",
    projectId: "",
    projectToken: emptyToken,
    threads: [],
  });

  assert.equal(loadedWithData, loadingEmptyProject);
  assert.equal(loadedEmpty.loading, false);
  assert.deepEqual(loadedEmpty.threads, []);
});
