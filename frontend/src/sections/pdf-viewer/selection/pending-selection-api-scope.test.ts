import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import {
  createElement,
  Fragment,
  useEffect,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { PdfViewerProvider, usePdfViewerActions } from "@/providers/PdfViewer";
import { SelectionProvider, useSelection } from "@/providers/selection";
import type {
  DocumentManagerCapability,
  PluginRegistry,
} from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";

const API_A_URL = "http://api-a.test";
const API_B_URL = "http://api-b.test";
const PROJECT_ID = "project-1";
const DOCUMENT_ID = "doc-1";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: [PROJECT_ID],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

function createSearchParams(apiUrl: string): URLSearchParams {
  return new URLSearchParams({
    apiUrl,
    assistantId: "assistant",
    documentIds: DOCUMENT_ID,
    projectId: PROJECT_ID,
  });
}

function createTestQueryClient(): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  const project = projectFixture(PROJECT_ID);
  const document = documentFixture(DOCUMENT_ID);
  for (const apiUrl of [API_A_URL, API_B_URL]) {
    queryClient.setQueryData(queryKeys.projects(apiUrl), [project]);
    queryClient.setQueryData(queryKeys.projectDocuments(apiUrl, PROJECT_ID), [
      document,
    ]);
  }
  return queryClient;
}

function createDocumentManager(): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => DOCUMENT_ID,
    getDocumentOrder: () => [DOCUMENT_ID],
    getOpenDocuments: () => [
      {
        error: null,
        id: DOCUMENT_ID,
        name: "Document.pdf",
        status: "loaded",
      },
    ],
    isDocumentOpen: (documentId) => documentId === DOCUMENT_ID,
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

function ViewerReadyProbe({ onReady }: { onReady: () => void }) {
  const { onViewerReady } = usePdfViewerActions();

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      onViewerReady(createRegistry());
      onReady();
    }, 0);
    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [onReady, onViewerReady]);

  return null;
}

function SelectionProbe({
  onSelection,
  onSetSelection,
}: {
  onSelection: (selection: PendingSelection | null) => void;
  onSetSelection: (
    setSelection: Dispatch<SetStateAction<PendingSelection | null>>,
  ) => void;
}) {
  const { pendingSelection, setPendingSelection } = useSelection();

  useEffect(() => {
    onSetSelection(setPendingSelection);
  }, [onSetSelection, setPendingSelection]);

  useEffect(() => {
    onSelection(pendingSelection);
  }, [onSelection, pendingSelection]);

  return null;
}

function PendingSelectionApiScopeHarness({
  apiUrl,
  children,
}: {
  apiUrl: string;
  children: ReactNode;
}) {
  const [queryClient] = useState(createTestQueryClient);
  const searchParams = createSearchParams(apiUrl);

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          "div",
          { hidden: true },
          createElement(
            SelectionProvider,
            null,
            createElement(PdfViewerProvider, null, children),
          ),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    resetUrlUpdateQueueOnMount: false,
    searchParams,
  });
}

beforeEach(() => {
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    projects: {},
  });
});

test("same-project API scope change clears the pending PDF selection", async () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: DOCUMENT_ID,
      viewerDocumentId: DOCUMENT_ID,
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Selected text",
  });
  let pendingSelection: PendingSelection | null = null;
  let setPendingSelection:
    | Dispatch<SetStateAction<PendingSelection | null>>
    | null = null;
  let viewerReady = false;
  const handleReady = () => {
    viewerReady = true;
  };
  const handleSelection = (nextSelection: PendingSelection | null) => {
    pendingSelection = nextSelection;
  };
  const handleSetSelection = (
    nextSetSelection: Dispatch<SetStateAction<PendingSelection | null>>,
  ) => {
    setPendingSelection = nextSetSelection;
  };

  const children = createElement(
    Fragment,
    null,
    createElement(ViewerReadyProbe, { onReady: handleReady }),
    createElement(SelectionProbe, {
      onSelection: handleSelection,
      onSetSelection: handleSetSelection,
    }),
  );

  const view = render(
    createElement(PendingSelectionApiScopeHarness, {
      apiUrl: API_A_URL,
      children,
    }),
  );

  await waitFor(() => {
    assert.equal(viewerReady, true);
    assert.ok(setPendingSelection);
  });

  await act(async () => {
    assert.ok(setPendingSelection);
    setPendingSelection(selection);
  });
  await waitFor(() => {
    assert.equal(pendingSelection, selection);
  });

  await act(async () => {
    view.rerender(
      createElement(PendingSelectionApiScopeHarness, {
        apiUrl: API_B_URL,
        children,
      }),
    );
  });

  await waitFor(() => {
    assert.equal(pendingSelection, null);
  });
});
