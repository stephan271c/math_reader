import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type ComponentProps } from "react";
import { renderToString } from "react-dom/server";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { ProjectDocumentList } from "./navigation/project-document-list";
import { getLocalViewerDocuments } from "./navigation/project-document-list-contracts";

type ProjectDocumentListProps = ComponentProps<typeof ProjectDocumentList>;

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

function projectDocumentListProps(
  overrides: Partial<ProjectDocumentListProps> = {},
): ProjectDocumentListProps {
  return {
    activateDocument: () => {},
    closeDocument: async () => {},
    isReady: true,
    onRetryProcessing: async () => {},
    openDocument: async () => {},
    projectDocuments: [],
    resolveDocumentId: (id) => id,
    retryingDocumentIds: new Set(),
    retryUpload: () => {},
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
    ...overrides,
  };
}

test("getLocalViewerDocuments returns open local documents with snapshots", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "temp-1": {
        id: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        uploadStatus: "uploading",
      },
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [],
      resolveDocumentId: (id) => id,
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});

test("getLocalViewerDocuments surfaces missing local document snapshots", () => {
  assert.throws(
    () =>
      getLocalViewerDocuments({
        projectDocuments: [],
        resolveDocumentId: (id) => id,
        viewerState: {
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {},
        },
      }),
    /Viewer state invariant violated: open document "temp-1" has no document snapshot\./,
  );
});

test("getLocalViewerDocuments surfaces missing project document snapshots", () => {
  assert.throws(
    () =>
      getLocalViewerDocuments({
        projectDocuments: [documentFixture("doc-1")],
        resolveDocumentId: (id) => id,
        viewerState: {
          openDocumentIds: ["doc-1"],
          activeDocumentId: "doc-1",
          documents: {},
        },
      }),
    /Viewer state invariant violated: open document "doc-1" has no document snapshot\./,
  );
});

test("getLocalViewerDocuments excludes project documents from local cards", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["doc-1", "temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "doc-1": {
        id: "doc-1",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      },
      "temp-1": {
        id: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      },
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [documentFixture("doc-1")],
      resolveDocumentId: (id) => id,
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});

test("ProjectDocumentList surfaces missing open document snapshots", () => {
  assert.throws(
    () =>
      renderToString(
        createElement(
          ProjectDocumentList,
          projectDocumentListProps({
            viewerState: {
              openDocumentIds: ["temp-1"],
              activeDocumentId: "temp-1",
              documents: {},
            },
          }),
        ),
      ),
    /Viewer state invariant violated: open document "temp-1" has no document snapshot\./,
  );
});

test("ProjectDocumentList renders valid local document cards", () => {
  const html = renderToString(
    createElement(
      ProjectDocumentList,
      projectDocumentListProps({
        viewerState: {
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {
            "temp-1": {
              id: "temp-1",
              name: "Local.pdf",
              status: "loaded",
              error: null,
              uploadStatus: "uploading",
            },
          },
        },
      }),
    ),
  );

  assert.match(html, /Local\.pdf/);
  assert.match(html, /uploading/);
  assert.match(html, /Active/);
});
