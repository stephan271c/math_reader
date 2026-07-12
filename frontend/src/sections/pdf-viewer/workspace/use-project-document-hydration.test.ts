import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode, useEffect, useRef, useState } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { DocumentRead } from "@/lib/backend-api";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  derivePdfWorkspaceHydrationDesiredState,
  useProjectDocumentHydration,
} from "./use-project-document-hydration";

function HydrationHarness({
  closeDocument = async () => undefined,
  hasDocumentIdsQuery,
  onActivateDocument = () => undefined,
  onMarkHydrated,
  onOpenDocument,
  persistedWorkspace,
  projectDocuments,
  reconcileOpenDocuments = false,
  selectedDocumentIds = [],
  viewerState,
}: {
  closeDocument?: (documentId: string) => Promise<void>;
  hasDocumentIdsQuery: boolean;
  onActivateDocument?: (documentId: string) => void;
  onMarkHydrated: (scopeKey: string) => void;
  onOpenDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  persistedWorkspace: {
    activeDocumentId: string | null;
    openDocumentIds: string[];
    pageByDocumentId: Record<string, number>;
    updatedAt: string;
  };
  projectDocuments: DocumentRead[];
  reconcileOpenDocuments?: boolean;
  selectedDocumentIds?: string[];
  viewerState: ViewerState;
}) {
  const viewerStateRef = useRef(viewerState);
  const currentPagesRef = useRef<Record<string, number>>({});
  const [, forceRender] = useState(0);
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerStateRef.current,
  });
  const desiredState = derivePdfWorkspaceHydrationDesiredState({
    apiUrl: "http://api.test",
    hasDocumentIdsQuery,
    hydrationScopeKey: "scope",
    isReady: true,
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded: true,
    projectId: "project-1",
    selectedDocumentIds,
    threadId: reconcileOpenDocuments ? "thread-1" : null,
  });
  const status = useProjectDocumentHydration({
    activateDocument: (documentId) => {
      onActivateDocument(documentId);
      viewerStateRef.current = {
        ...viewerStateRef.current,
        activeDocumentId: documentId,
      };
      forceRender((current) => current + 1);
    },
    closeDocument: async (documentId) => {
      await closeDocument(documentId);
      const current = viewerStateRef.current;
      const { [documentId]: _closed, ...documents } = current.documents;
      const openDocumentIds = current.openDocumentIds.filter(
        (openDocumentId) => openDocumentId !== documentId,
      );
      viewerStateRef.current = {
        activeDocumentId:
          current.activeDocumentId === documentId
            ? (openDocumentIds[0] ?? null)
            : current.activeDocumentId,
        documents,
        openDocumentIds,
      };
      forceRender((value) => value + 1);
    },
    desiredState,
    getViewerSnapshot: () => ({
      viewerState: viewerStateRef.current,
      currentPageByDocument: currentPagesRef.current,
    }),
    openDocument: async (document, options) => {
      await onOpenDocument(document, options);
      const current = viewerStateRef.current;
      viewerStateRef.current = {
        ...current,
        documents: {
          ...current.documents,
          [document.id]: createProjectViewerDocumentSnapshot({
            id: document.id,
            name: document.title,
            status: "loaded",
            error: null,
          }),
        },
        openDocumentIds: current.openDocumentIds.includes(document.id)
          ? current.openDocumentIds
          : [...current.openDocumentIds, document.id],
      };
      if (options?.initialPageNumber !== undefined) {
        currentPagesRef.current = {
          ...currentPagesRef.current,
          [document.id]: options.initialPageNumber as number,
        };
      }
      forceRender((value) => value + 1);
    },
    reportFailure: () => undefined,
    viewerIdentity,
  });
  useEffect(() => {
    if (status.status === "hydrated") onMarkHydrated("scope");
  }, [onMarkHydrated, status.status]);
  return null;
}

test("thread hydration uses persisted workspace instead of stale selected document IDs", async () => {
  const openedDocuments: Array<{
    documentId: string;
    options?: OpenDocumentOptions;
  }> = [];
  const activatedDocuments: string[] = [];
  const hydratedScopes: string[] = [];
  const viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };

  render(
    createElement(
      StrictMode,
      null,
      createElement(HydrationHarness, {
        hasDocumentIdsQuery: false,
        onActivateDocument: (documentId) => activatedDocuments.push(documentId),
        onMarkHydrated: (scopeKey) => hydratedScopes.push(scopeKey),
        onOpenDocument: async (document, options) => {
          openedDocuments.push({ documentId: document.id, options });
        },
        persistedWorkspace: {
          activeDocumentId: "thread-doc",
          openDocumentIds: ["thread-doc"],
          pageByDocumentId: { "thread-doc": 6 },
          updatedAt: "",
        },
        projectDocuments: [
          documentFixture("thread-doc"),
          documentFixture("stale-url-doc"),
        ],
        selectedDocumentIds: ["stale-url-doc"],
        viewerState,
      }),
    ),
  );

  await waitFor(() => {
    assert.deepEqual(openedDocuments, [
      {
        documentId: "thread-doc",
        options: { autoActivate: false, initialPageNumber: 6 },
      },
    ]);
    assert.deepEqual(activatedDocuments, ["thread-doc"]);
    assert.deepEqual(hydratedScopes, ["scope"]);
  });
});

test("thread hydration closes stale project and unresolved local viewer documents", async () => {
  const closedDocuments: string[] = [];
  const viewerState: ViewerState = {
    activeDocumentId: "stale-doc",
    openDocumentIds: ["stale-doc", "local-viewer-doc", "thread-doc"],
    documents: {
      "stale-doc": createProjectViewerDocumentSnapshot({
        id: "stale-doc",
        name: "Stale.pdf",
        status: "loaded",
        error: null,
      }),
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        viewerId: "local-viewer-doc",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      "thread-doc": createProjectViewerDocumentSnapshot({
        id: "thread-doc",
        name: "Thread.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  render(
    createElement(HydrationHarness, {
      closeDocument: async (documentId) => {
        closedDocuments.push(documentId);
      },
      hasDocumentIdsQuery: false,
      onMarkHydrated: () => undefined,
      onOpenDocument: async () => undefined,
      persistedWorkspace: {
        activeDocumentId: "thread-doc",
        openDocumentIds: ["thread-doc"],
        pageByDocumentId: {},
        updatedAt: "",
      },
      projectDocuments: [documentFixture("thread-doc")],
      reconcileOpenDocuments: true,
      viewerState,
    }),
  );

  await waitFor(() => {
    assert.deepEqual(closedDocuments, ["stale-doc", "local-viewer-doc"]);
  });
});
