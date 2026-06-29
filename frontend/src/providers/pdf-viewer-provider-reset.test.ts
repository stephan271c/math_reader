import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";
import {
  createElement,
  type Dispatch,
  useCallback,
  useEffect,
  useState,
  type ReactNode,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { SelectionProvider, useSelection } from "@/providers/selection";
import {
  PdfViewerProvider,
  usePdfViewerActions,
  usePdfViewerState,
} from "./PdfViewer";
import type {
  DocumentManagerCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import { useProjectWorkspaceSync } from "./Project";

const API_A_URL = "http://api-a.test";
const API_B_URL = "http://api-b.test";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function pendingSelectionFixture() {
  return createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  });
}

function createSearchParams(apiUrl: string, projectId: string) {
  return new URLSearchParams({
    apiUrl,
    assistantId: "assistant",
    projectId,
  });
}

function createTestQueryClient(projectId: string) {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  const project = projectFixture(projectId);
  for (const apiUrl of [API_A_URL, API_B_URL]) {
    queryClient.setQueryData(queryKeys.projects(apiUrl), [project]);
    queryClient.setQueryData(queryKeys.projectDocuments(apiUrl, projectId), []);
  }
  return queryClient;
}

function ProjectWorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function createDocumentManager(): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => "doc-1",
    getDocumentOrder: () => ["doc-1"],
    getOpenDocuments: () => [
      {
        error: null,
        id: "doc-1",
        name: "Document.pdf",
        status: "loaded",
      },
    ],
    isDocumentOpen: (documentId) => documentId === "doc-1",
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
  };
}

function createRegistry(): PluginRegistry {
  const documentManager = createDocumentManager();
  return {
    getPlugin: (name) =>
      name === "document-manager"
        ? { provides: () => documentManager }
        : undefined,
  };
}

function ViewerReadyProbe({ onReady }: { onReady?: () => void }) {
  const { onViewerReady } = usePdfViewerActions();

  useEffect(() => {
    let cancelled = false;
    queueMicrotask(() => {
      if (cancelled) {
        return;
      }
      onViewerReady(createRegistry());
      onReady?.();
    });
    return () => {
      cancelled = true;
    };
  }, [onReady, onViewerReady]);

  return null;
}

function ViewerStateProbe({
  onState,
}: {
  onState?: (viewerState: ViewerState) => void;
}) {
  const { viewerState } = usePdfViewerState();

  useEffect(() => {
    onState?.(viewerState);
  }, [onState, viewerState]);

  return null;
}

function SelectionProbe({
  onSelection,
  onSetSelection,
}: {
  onSelection?: (selection: PendingSelection | null) => void;
  onSetSelection?: (
    setSelection: Dispatch<SetStateAction<PendingSelection | null>>,
  ) => void;
}) {
  const { pendingSelection, setPendingSelection } = useSelection();

  useEffect(() => {
    onSetSelection?.(setPendingSelection);
  }, [onSetSelection, setPendingSelection]);

  useEffect(() => {
    onSelection?.(pendingSelection);
  }, [onSelection, pendingSelection]);

  return null;
}

function PdfViewerResetHarness({
  apiUrl,
  children,
  onViewerState,
  onViewerReady,
  projectId,
}: {
  apiUrl: string;
  children?: ReactNode;
  onViewerState?: (viewerState: ViewerState) => void;
  onViewerReady?: () => void;
  projectId: string;
}) {
  const [queryClient] = useState(() => createTestQueryClient(projectId));
  const [searchParams, setSearchParams] = useState(() =>
    createSearchParams(apiUrl, projectId),
  );

  useEffect(() => {
    setSearchParams(createSearchParams(apiUrl, projectId));
  }, [apiUrl, projectId]);
  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  const handleUrlUpdate = useCallback((event: UrlUpdateEvent) => {
    setSearchParams(new URLSearchParams(event.searchParams));
  }, []);

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          "div",
          { hidden: true },
          createElement(ProjectWorkspaceSyncProbe),
          createElement(
            SelectionProvider,
            null,
            createElement(
              PdfViewerProvider,
              null,
              createElement(ViewerReadyProbe, { onReady: onViewerReady }),
              createElement(ViewerStateProbe, { onState: onViewerState }),
              children ?? null,
            ),
          ),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    onUrlUpdate: handleUrlUpdate,
    searchParams,
  });
}

beforeEach(() => {
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    projects: {},
  });
});

test("PDF viewer provider clears pending selection when API scope changes for the same project", async () => {
  const projectId = "project-1";
  let viewerReadyCount = 0;
  let latestViewerState: ViewerState | null = null;
  let latestPendingSelection: PendingSelection | null = null;
  let setPendingSelection: Dispatch<
    SetStateAction<PendingSelection | null>
  > | null = null;
  const recordViewerReady = () => {
    viewerReadyCount += 1;
  };
  const recordViewerState = (viewerState: ViewerState) => {
    latestViewerState = viewerState;
  };
  const recordSelection = (selection: PendingSelection | null) => {
    latestPendingSelection = selection;
  };
  const recordSetSelection = (
    nextSetSelection: Dispatch<SetStateAction<PendingSelection | null>>,
  ) => {
    setPendingSelection = nextSetSelection;
  };

  let view!: ReturnType<typeof render>;
  await act(async () => {
    view = render(
      createElement(PdfViewerResetHarness, {
        apiUrl: API_A_URL,
        children: createElement(SelectionProbe, {
          onSelection: recordSelection,
          onSetSelection: recordSetSelection,
        }),
        onViewerState: recordViewerState,
        onViewerReady: recordViewerReady,
        projectId,
      }),
    );
  });

  await waitFor(() => {
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, projectId);
    assert.equal(viewerReadyCount >= 1, true);
    assert.equal(latestViewerState?.openDocumentIds.includes("doc-1"), true);
  });

  await act(async () => {
    assert.ok(setPendingSelection);
    setPendingSelection(pendingSelectionFixture());
  });
  await waitFor(() => {
    assert.ok(latestPendingSelection);
  });

  await act(async () => {
    view.rerender(
      createElement(PdfViewerResetHarness, {
        apiUrl: API_B_URL,
        children: createElement(SelectionProbe, {
          onSelection: recordSelection,
          onSetSelection: recordSetSelection,
        }),
        onViewerState: recordViewerState,
        onViewerReady: recordViewerReady,
        projectId,
      }),
    );
  });

  await waitFor(() => {
    const state = useWorkspaceStateStore.getState();
    assert.equal(state.activeProjectId, projectId);
    assert.equal(latestPendingSelection, null);
  });
});
