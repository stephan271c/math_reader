import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead } from "@/lib/backend-api";
import {
  loadActiveProjectDocuments,
  type ProjectDocumentLoadEvent,
} from "./project-document-load";

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

test("successful project document load stores documents and marks loading complete", async () => {
  const documents = [documentFixture("doc-1")];
  const events: ProjectDocumentLoadEvent[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    listProjectDocuments: async (apiUrl, projectId) => {
      assert.equal(apiUrl, "http://api.test");
      assert.equal(projectId, "project-1");
      return documents;
    },
    projectId: "project-1",
  });

  assert.deepEqual(events, [
    {
      type: "documentsLoading",
      loadGeneration: 0,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
    {
      type: "documentsLoaded",
      documents,
      loadGeneration: 0,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
  ]);
});

test("silent project document refresh records ownership without a loading event", async () => {
  const documents = [documentFixture("doc-1")];
  const events: ProjectDocumentLoadEvent[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    listProjectDocuments: async (apiUrl, projectId) => {
      assert.equal(apiUrl, "http://api.test");
      assert.equal(projectId, "project-1");
      return documents;
    },
    loadGeneration: 2,
    notifyLoading: false,
    projectId: "project-1",
  });

  assert.deepEqual(events, [
    {
      type: "documentsRefreshStarted",
      loadGeneration: 2,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
    {
      type: "documentsLoaded",
      documents,
      loadGeneration: 2,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
  ]);
});

test("failed project document load clears documents and marks loading complete", async () => {
  const error = new Error("network failed");
  const events: ProjectDocumentLoadEvent[] = [];
  const errors: unknown[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    listProjectDocuments: async () => {
      throw error;
    },
    onError: (caughtError) => errors.push(caughtError),
    projectId: "project-1",
  });

  assert.deepEqual(events, [
    {
      type: "documentsLoading",
      loadGeneration: 0,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
    {
      type: "documentsLoadFailed",
      error,
      loadGeneration: 0,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
  ]);
  assert.deepEqual(errors, [error]);
});

test("failed silent project document refresh records refresh failure ownership", async () => {
  const error = new Error("refresh failed");
  const events: ProjectDocumentLoadEvent[] = [];
  const errors: unknown[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    listProjectDocuments: async () => {
      throw error;
    },
    loadGeneration: 2,
    notifyLoading: false,
    onError: (caughtError) => errors.push(caughtError),
    projectId: "project-1",
  });

  assert.deepEqual(events, [
    {
      type: "documentsRefreshStarted",
      loadGeneration: 2,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
    {
      type: "documentsRefreshFailed",
      error,
      loadGeneration: 2,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
  ]);
  assert.deepEqual(errors, [error]);
});

test("missing project id clears documents and marks loading complete without a request", async () => {
  const events: ProjectDocumentLoadEvent[] = [];
  let requested = false;

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    listProjectDocuments: async () => {
      requested = true;
      return [];
    },
    projectId: "",
  });

  assert.equal(requested, false);
  assert.deepEqual(events, [
    {
      type: "documentsLoaded",
      documents: [],
      loadGeneration: 0,
      projectId: "",
      projectSourceKey: "http://api.test",
    },
  ]);
});

test("cancelled project document load does not apply request result", async () => {
  const documents = [documentFixture("doc-1")];
  const events: ProjectDocumentLoadEvent[] = [];
  let cancelled = false;

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    dispatch: (event) => events.push(event),
    isCancelled: () => cancelled,
    listProjectDocuments: async () => {
      cancelled = true;
      return documents;
    },
    projectId: "project-1",
  });

  assert.deepEqual(events, [
    {
      type: "documentsLoading",
      loadGeneration: 0,
      projectId: "project-1",
      projectSourceKey: "http://api.test",
    },
  ]);
});
