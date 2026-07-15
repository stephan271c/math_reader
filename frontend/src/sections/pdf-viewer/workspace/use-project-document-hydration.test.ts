import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode, useEffect, useRef, useState } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { DocumentRead } from "@/lib/api/backend";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { PdfWorkspaceHydrationFailure } from "./pdf-workspace-hydration-coordinator";
import {
  derivePdfWorkspaceHydrationDesiredState,
  type PdfWorkspaceHydrationController,
  useProjectDocumentHydration,
} from "./use-project-document-hydration";

function HydrationHarness({
  closeDocument = async () => undefined,
  hasDocumentIdsQuery,
  onActivateDocument = () => undefined,
  onController = () => undefined,
  onMarkHydrated,
  onOpenDocument,
  onReportFailure = () => undefined,
  persistedWorkspace,
  projectDocuments,
  reconcileOpenDocuments = false,
  selectedDocumentIds = [],
  viewerState,
}: {
  closeDocument?: (documentId: string) => Promise<void>;
  hasDocumentIdsQuery: boolean;
  onActivateDocument?: (documentId: string) => void;
  onController?: (controller: PdfWorkspaceHydrationController) => void;
  onMarkHydrated: (scopeKey: string) => void;
  onOpenDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  onReportFailure?: (failure: PdfWorkspaceHydrationFailure) => void;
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
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded: true,
    projectId: "project-1",
    selectedDocumentIds,
    threadId: reconcileOpenDocuments ? "thread-1" : null,
  });
  const hydration = useProjectDocumentHydration({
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
    reportFailure: onReportFailure,
    viewerIdentity,
  });
  useEffect(() => {
    onController(hydration);
  }, [hydration, onController]);
  useEffect(() => {
    if (hydration.status.status === "hydrated") onMarkHydrated("scope");
  }, [hydration.status.status, onMarkHydrated]);
  return null;
}

test("an empty workspace becomes a hydration target without viewer readiness", () => {
  const desiredState = derivePdfWorkspaceHydrationDesiredState({
    apiUrl: "http://api.test",
    hasDocumentIdsQuery: false,
    hydrationScopeKey: "empty-scope",
    persistedWorkspace: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      updatedAt: "",
    },
    projectDocuments: [],
    projectDocumentsLoaded: true,
    projectId: "project-empty",
    selectedDocumentIds: [],
    threadId: null,
  });

  assert.equal(desiredState.kind, "target");
  if (desiredState.kind !== "target") return;
  assert.deepEqual(desiredState.documents, []);
  assert.deepEqual(desiredState.desiredDocumentIds, []);
  assert.equal(desiredState.desiredActiveDocumentId, null);
});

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

test("hydration facade exposes a stable current-target retry command", async () => {
  const controllers: PdfWorkspaceHydrationController[] = [];
  let openAttempts = 0;
  let shouldFail = true;
  const onController = (controller: PdfWorkspaceHydrationController) => {
    controllers.push(controller);
  };
  const harness = () =>
    createElement(HydrationHarness, {
      hasDocumentIdsQuery: false,
      onController,
      onMarkHydrated: () => undefined,
      onOpenDocument: async () => {
        openAttempts += 1;
        if (shouldFail) throw new Error("transient open failure");
      },
      persistedWorkspace: {
        activeDocumentId: "doc-a",
        openDocumentIds: ["doc-a"],
        pageByDocumentId: {},
        updatedAt: "",
      },
      projectDocuments: [documentFixture("doc-a")],
      viewerState: {
        activeDocumentId: null,
        documents: {},
        openDocumentIds: [],
      },
    });

  const view = render(harness());
  await waitFor(() => {
    assert.equal(controllers.at(-1)?.status.status, "failed");
  });
  const failedController = controllers.at(-1);
  assert.ok(failedController);
  assert.equal(openAttempts, 1);

  view.rerender(harness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts, 1);
  assert.equal(
    controllers.at(-1)?.retryFailedTarget,
    failedController.retryFailedTarget,
  );

  shouldFail = false;
  let retryAdmitted = false;
  await act(async () => {
    retryAdmitted = failedController.retryFailedTarget(
      failedController.status.status === "failed"
        ? failedController.status.targetKey
        : "",
    );
  });
  assert.equal(retryAdmitted, true);
  await waitFor(() => {
    assert.equal(controllers.at(-1)?.status.status, "hydrated");
  });
  assert.equal(openAttempts, 2);
  assert.equal(
    controllers.at(-1)?.retryFailedTarget,
    failedController.retryFailedTarget,
  );

  view.unmount();
});

test("a failed hydration retry command becomes inert on unmount", async () => {
  const controllers: PdfWorkspaceHydrationController[] = [];
  const failures: PdfWorkspaceHydrationFailure[] = [];
  let openAttempts = 0;
  const view = render(
    createElement(HydrationHarness, {
      hasDocumentIdsQuery: false,
      onController: (controller) => controllers.push(controller),
      onMarkHydrated: () => undefined,
      onOpenDocument: async () => {
        openAttempts += 1;
        throw new Error("open failed");
      },
      onReportFailure: (failure) => failures.push(failure),
      persistedWorkspace: {
        activeDocumentId: "doc-a",
        openDocumentIds: ["doc-a"],
        pageByDocumentId: {},
        updatedAt: "",
      },
      projectDocuments: [documentFixture("doc-a")],
      viewerState: {
        activeDocumentId: null,
        documents: {},
        openDocumentIds: [],
      },
    }),
  );

  await waitFor(() => {
    assert.equal(controllers.at(-1)?.status.status, "failed");
  });
  const failedController = controllers.at(-1);
  assert.ok(failedController);
  assert.equal(failedController.status.status, "failed");
  const targetKey = failedController.status.targetKey;
  const controllerCount = controllers.length;

  view.unmount();
  assert.equal(failedController.retryFailedTarget(targetKey), false);
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(openAttempts, 1);
  assert.equal(failures.length, 1);
  assert.equal(controllers.length, controllerCount);
});
