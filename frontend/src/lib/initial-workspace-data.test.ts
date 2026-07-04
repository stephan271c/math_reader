import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import { DEFAULT_API_URL } from "@/lib/chat-config";
import { loadInitialWorkspaceData } from "./initial-workspace-data";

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

test("initial workspace loader fetches explicit project documents and threads without store caching", async () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const documents = [documentFixture("doc-1")];
  const threads = [threadFixture("thread-1", "project-2")];
  const calls: string[] = [];

  const initialData = await loadInitialWorkspaceData(
    {
      apiUrl: DEFAULT_API_URL,
      assistantId: "assistant-a",
      projectId: "project-2",
    },
    {
      listProjects: async (apiUrl, requestOptions) => {
        calls.push(`projects:${apiUrl}:${requestOptions?.cache}`);
        return projects;
      },
      listProjectDocuments: async (apiUrl, projectId, requestOptions) => {
        calls.push(`documents:${apiUrl}:${projectId}:${requestOptions?.cache}`);
        return documents;
      },
      listProjectChatThreadsForApi: async (
        apiUrl,
        projectId,
        requestOptions,
      ) => {
        calls.push(
          `threads:${apiUrl}:${projectId}:${requestOptions?.cache}:${requestOptions?.offset}:${requestOptions?.limit}`,
        );
        return threads;
      },
    },
  );

  assert.deepEqual(calls, [
    `projects:${DEFAULT_API_URL}:no-store`,
    `documents:${DEFAULT_API_URL}:project-2:no-store`,
    `threads:${DEFAULT_API_URL}:project-2:no-store:0:51`,
  ]);
  assert.deepEqual(initialData, {
    activeProjectId: "project-2",
    apiUrl: DEFAULT_API_URL,
    assistantId: "assistant-a",
    hasProjectIdQuery: true,
    projectDocuments: documents,
    projects,
    requestedProjectId: "project-2",
    threads,
  });
});

test("initial workspace loader skips server fetches for untrusted custom apiUrl", async () => {
  let projectRequests = 0;

  const initialData = await loadInitialWorkspaceData(
    { apiUrl: "http://custom-api.test" },
    {
      listProjects: async () => {
        projectRequests += 1;
        return [projectFixture("project-1")];
      },
      listProjectDocuments: async () => [],
      listProjectChatThreadsForApi: async () => [],
    },
  );

  assert.equal(initialData, null);
  assert.equal(projectRequests, 0);
});

test("initial workspace loader allows explicit server apiUrl allowlist origins", async () => {
  const previousAllowlist = process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST;
  process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST = "http://allowed-api.test";

  try {
    const projects = [projectFixture("project-1")];
    const requestedApiUrl = "http://allowed-api.test";
    const calls: string[] = [];

    const initialData = await loadInitialWorkspaceData(
      { apiUrl: requestedApiUrl },
      {
        listProjects: async (apiUrl, requestOptions) => {
          calls.push(`projects:${apiUrl}:${requestOptions?.cache}`);
          return projects;
        },
        listProjectDocuments: async () => [],
        listProjectChatThreadsForApi: async () => [],
      },
    );

    assert.deepEqual(calls, [`projects:${requestedApiUrl}:no-store`]);
    assert.equal(initialData?.apiUrl, requestedApiUrl);
    assert.deepEqual(initialData?.projects, projects);
  } finally {
    if (previousAllowlist === undefined) {
      delete process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST;
    } else {
      process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST = previousAllowlist;
    }
  }
});

test("initial workspace loader keeps no-query server data projects-only", async () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  let documentRequests = 0;
  let threadRequests = 0;

  const initialData = await loadInitialWorkspaceData(
    {},
    {
      listProjects: async () => projects,
      listProjectDocuments: async () => {
        documentRequests += 1;
        return [];
      },
      listProjectChatThreadsForApi: async () => {
        threadRequests += 1;
        return [];
      },
    },
  );

  assert.equal(documentRequests, 0);
  assert.equal(threadRequests, 0);
  assert.equal(initialData?.activeProjectId, "");
  assert.deepEqual(initialData?.projects, projects);
  assert.equal(initialData?.hasProjectIdQuery, false);
  assert.equal(initialData?.requestedProjectId, "");
  assert.equal(initialData?.projectDocuments, undefined);
  assert.equal(initialData?.threads, undefined);
});

test("initial workspace loader normalizes invalid project query before parallel resource fetches", async () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const fetchedProjectIds: string[] = [];

  const initialData = await loadInitialWorkspaceData(
    { projectId: "missing-project" },
    {
      listProjects: async () => projects,
      listProjectDocuments: async (_apiUrl, projectId) => {
        fetchedProjectIds.push(`documents:${projectId}`);
        return [];
      },
      listProjectChatThreadsForApi: async (_apiUrl, projectId) => {
        fetchedProjectIds.push(`threads:${projectId}`);
        return [];
      },
    },
  );

  assert.equal(initialData?.activeProjectId, "project-1");
  assert.equal(initialData?.requestedProjectId, "missing-project");
  assert.deepEqual(fetchedProjectIds, [
    "documents:project-1",
    "threads:project-1",
  ]);
});

test("initial workspace loader falls back to client loading when project list fails", async () => {
  const initialData = await loadInitialWorkspaceData(
    {},
    {
      listProjects: async () => {
        throw new Error("projects failed");
      },
      listProjectDocuments: async () => [],
      listProjectChatThreadsForApi: async () => [],
    },
  );

  assert.equal(initialData, null);
});
