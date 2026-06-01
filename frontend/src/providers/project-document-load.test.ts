import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead } from "@/lib/backend-api";
import { loadActiveProjectDocuments } from "./project-document-load";

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    content_type: "application/pdf",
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
  const documentUpdates: DocumentRead[][] = [];
  const loadedUpdates: boolean[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    listProjectDocuments: async (apiUrl, projectId) => {
      assert.equal(apiUrl, "http://api.test");
      assert.equal(projectId, "project-1");
      return documents;
    },
    projectId: "project-1",
    setProjectDocuments: (items) => documentUpdates.push(items),
    setProjectDocumentsLoaded: (loaded) => loadedUpdates.push(loaded),
  });

  assert.deepEqual(documentUpdates, [[], documents]);
  assert.deepEqual(loadedUpdates, [false, true]);
});

test("failed project document load clears documents and marks loading complete", async () => {
  const error = new Error("network failed");
  const documentUpdates: DocumentRead[][] = [];
  const loadedUpdates: boolean[] = [];
  const errors: unknown[] = [];

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    listProjectDocuments: async () => {
      throw error;
    },
    onError: (caughtError) => errors.push(caughtError),
    projectId: "project-1",
    setProjectDocuments: (items) => documentUpdates.push(items),
    setProjectDocumentsLoaded: (loaded) => loadedUpdates.push(loaded),
  });

  assert.deepEqual(documentUpdates, [[], []]);
  assert.deepEqual(loadedUpdates, [false, true]);
  assert.deepEqual(errors, [error]);
});

test("missing project id clears documents and marks loading complete without a request", async () => {
  const documentUpdates: DocumentRead[][] = [];
  const loadedUpdates: boolean[] = [];
  let requested = false;

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    listProjectDocuments: async () => {
      requested = true;
      return [];
    },
    projectId: "",
    setProjectDocuments: (items) => documentUpdates.push(items),
    setProjectDocumentsLoaded: (loaded) => loadedUpdates.push(loaded),
  });

  assert.equal(requested, false);
  assert.deepEqual(documentUpdates, [[]]);
  assert.deepEqual(loadedUpdates, [true]);
});

test("cancelled project document load does not apply request result", async () => {
  const documents = [documentFixture("doc-1")];
  const documentUpdates: DocumentRead[][] = [];
  const loadedUpdates: boolean[] = [];
  let cancelled = false;

  await loadActiveProjectDocuments({
    apiUrl: "http://api.test",
    isCancelled: () => cancelled,
    listProjectDocuments: async () => {
      cancelled = true;
      return documents;
    },
    projectId: "project-1",
    setProjectDocuments: (items) => documentUpdates.push(items),
    setProjectDocumentsLoaded: (loaded) => loadedUpdates.push(loaded),
  });

  assert.deepEqual(documentUpdates, [[]]);
  assert.deepEqual(loadedUpdates, [false]);
});
