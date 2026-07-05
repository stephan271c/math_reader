import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import { DEFAULT_API_URL } from "@/lib/chat-config";
import type { ChatThread } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { queryKeys } from "@/lib/query-keys";
import {
  initialWorkspaceSeedKey,
  seedInitialWorkspaceQueryData,
} from "./query-client-provider";

const now = "2026-06-22T12:00:00.000Z";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: now,
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: now,
  };
}

function threadFixture(id: string, projectId: string): ChatThread {
  return {
    created_at: now,
    id,
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function initialWorkspaceData(
  overrides: Partial<InitialWorkspaceData> = {},
): InitialWorkspaceData {
  return {
    activeProjectId: "project-1",
    apiUrl: DEFAULT_API_URL,
    assistantId: "assistant-1",
    hasProjectIdQuery: true,
    projectDocuments: [documentFixture("document-1")],
    projects: [projectFixture("project-1")],
    requestedProjectId: "project-1",
    threads: [threadFixture("thread-1", "project-1")],
    ...overrides,
  };
}

function initialThreadHistoryKey(projectId = "project-1") {
  return selectedProjectThreadHistoryInfiniteKey(DEFAULT_API_URL, projectId);
}

test("seedInitialWorkspaceQueryData seeds projects and active project resources", () => {
  const queryClient = new QueryClient();
  const initialData = initialWorkspaceData();

  seedInitialWorkspaceQueryData(queryClient, initialData);

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    initialData.projects,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    ),
    initialData.projectDocuments,
  );
  assert.deepEqual(
    queryClient.getQueryData(initialThreadHistoryKey()),
    selectedProjectThreadHistoryInfiniteData(initialData.threads ?? []),
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.projectThreads(DEFAULT_API_URL, "project-1"),
    ),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.threadMessages(DEFAULT_API_URL, "thread-1"),
    ),
    undefined,
  );
});

test("seedInitialWorkspaceQueryData keeps no-query initial data projects-only", () => {
  const queryClient = new QueryClient();
  const initialData = initialWorkspaceData({
    activeProjectId: "",
    hasProjectIdQuery: false,
    projectDocuments: undefined,
    requestedProjectId: "",
    threads: undefined,
  });

  seedInitialWorkspaceQueryData(queryClient, initialData);

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    initialData.projects,
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments(DEFAULT_API_URL, "")),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(initialThreadHistoryKey("")),
    undefined,
  );
});

test("seedInitialWorkspaceQueryData ignores null initial data", () => {
  const queryClient = new QueryClient();

  seedInitialWorkspaceQueryData(queryClient, null);

  assert.equal(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    undefined,
  );
});

test("seedInitialWorkspaceQueryData does not overwrite existing cache data", () => {
  const queryClient = new QueryClient();
  const existingProjects = [projectFixture("project-existing")];
  const existingDocuments = [documentFixture("document-existing")];
  const existingThreads = [threadFixture("thread-existing", "project-1")];
  const existingThreadData =
    selectedProjectThreadHistoryInfiniteData(existingThreads);

  queryClient.setQueryData(
    queryKeys.projects(DEFAULT_API_URL),
    existingProjects,
  );
  queryClient.setQueryData(
    queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    existingDocuments,
  );
  queryClient.setQueryData(initialThreadHistoryKey(), existingThreadData);

  seedInitialWorkspaceQueryData(queryClient, initialWorkspaceData());

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    existingProjects,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    ),
    existingDocuments,
  );
  assert.deepEqual(
    queryClient.getQueryData(initialThreadHistoryKey()),
    existingThreadData,
  );
});

test("seedInitialWorkspaceQueryData ignores selected-shaped data under a non-canonical profile", () => {
  const queryClient = new QueryClient();
  const otherProfileKey = queryKeys.projectThreadsInfinite(
    DEFAULT_API_URL,
    "project-1",
    "nonCanonicalSelectedShape",
  );
  const otherProfileData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-other-profile", "project-1"),
  ]);
  const seededThreads = [threadFixture("thread-selected", "project-1")];

  queryClient.setQueryData(otherProfileKey, otherProfileData);

  seedInitialWorkspaceQueryData(
    queryClient,
    initialWorkspaceData({ threads: undefined }),
  );

  assert.equal(queryClient.getQueryData(initialThreadHistoryKey()), undefined);
  assert.deepEqual(queryClient.getQueryData(otherProfileKey), otherProfileData);

  seedInitialWorkspaceQueryData(
    queryClient,
    initialWorkspaceData({ threads: seededThreads }),
  );

  assert.deepEqual(
    queryClient.getQueryData(initialThreadHistoryKey()),
    selectedProjectThreadHistoryInfiniteData(seededThreads),
  );
  assert.deepEqual(queryClient.getQueryData(otherProfileKey), otherProfileData);
});

test("initialWorkspaceSeedKey distinguishes same-count payloads with different ids", () => {
  const first = initialWorkspaceData();
  const second = initialWorkspaceData({
    projectDocuments: [documentFixture("document-2")],
    projects: [projectFixture("project-2")],
    threads: [threadFixture("thread-2", "project-2")],
  });

  assert.notEqual(
    initialWorkspaceSeedKey(first),
    initialWorkspaceSeedKey(second),
  );
});
