import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  useCallback,
  useEffect,
  useMemo,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { useSearchParams } from "next/navigation";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";

import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import {
  createProjectViewerDocumentSnapshot,
  createViewerState,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
  usePdfViewerDocument,
} from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { SelectionProvider, useSelection } from "@/providers/selection";
import { usePdfViewerSelectionController } from "./use-pdf-viewer-selection-controller";

const API_URL_A = "http://api-a.test";
const API_URL_B = "http://api-b.test";
const ASSISTANT_ID = "assistant";
const PROJECT_ID = "project-1";
const DOCUMENT_ID = "doc-1";

function createApiScopeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function makeSearchParams(apiUrl: string): URLSearchParams {
  return new URLSearchParams({
    apiUrl,
    assistantId: ASSISTANT_ID,
    projectId: PROJECT_ID,
  });
}

function selectionFixture(): PendingSelection {
  return createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: DOCUMENT_ID,
      viewerDocumentId: DOCUMENT_ID,
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Selected text",
  });
}

function openDocumentViewerState(): ViewerState {
  return {
    activeDocumentId: DOCUMENT_ID,
    openDocumentIds: [DOCUMENT_ID],
    documents: {
      [DOCUMENT_ID]: createProjectViewerDocumentSnapshot({
        id: DOCUMENT_ID,
        name: "Document.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

function viewerStateForApiScope(apiUrl: string): ViewerState {
  return apiUrl === API_URL_A ? openDocumentViewerState() : createViewerState();
}

function ApiScopeRouteHarness({
  apiUrl,
  children,
}: {
  apiUrl: string;
  children?: ReactNode;
}) {
  return createElement(
    SearchParamsContext.Provider,
    {
      value: makeSearchParams(apiUrl),
    },
    children,
  );
}

function RouteBackedPdfViewerStateProvider({
  children,
}: {
  children: ReactNode;
}) {
  const searchParams = useSearchParams();
  const apiUrl = searchParams.get("apiUrl") ?? "";
  const viewerState = useMemo(() => viewerStateForApiScope(apiUrl), [apiUrl]);
  const documentContextValue = useMemo<PdfViewerDocumentContextValue>(
    () => ({
      activateDocument: () => {},
      closeDocument: async () => {},
      currentPageByDocument: {},
      isReady: true,
      isDocumentOpen: () => false,
      openDocument: async () => {},
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    }),
    [viewerState],
  );

  return createElement(
    PdfViewerDocumentContext.Provider,
    {
      value: documentContextValue,
    },
    children,
  );
}

function PdfViewerSelectionControllerBridge() {
  const searchParams = useSearchParams();
  const apiUrl = searchParams.get("apiUrl") ?? "";
  const { viewerState } = usePdfViewerDocument();
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
    [viewerState],
  );
  const getViewerDocuments = useCallback(
    () => viewerState.documents,
    [viewerState.documents],
  );

  usePdfViewerSelectionController({
    apiUrl,
    clearDocumentHighlights: () => true,
    getViewerDocuments,
    highlightOpenDocumentRegions: () => true,
    registerSelectionHandler: () => () => undefined,
    viewerIdentity,
    viewerState,
  });

  return null;
}

function SelectionProbe({
  onPendingSelection,
  onSetter,
}: {
  onPendingSelection: (pendingSelection: PendingSelection | null) => void;
  onSetter: (setter: Dispatch<SetStateAction<PendingSelection | null>>) => void;
}) {
  const { pendingSelection, setPendingSelection } = useSelection();

  useEffect(() => {
    onSetter(setPendingSelection);
  }, [onSetter, setPendingSelection]);
  useEffect(() => {
    onPendingSelection(pendingSelection);
  }, [onPendingSelection, pendingSelection]);

  return null;
}

function ViewerStateProbe({
  onViewerState,
}: {
  onViewerState: (viewerState: ViewerState) => void;
}) {
  const { viewerState } = usePdfViewerDocument();

  useEffect(() => {
    onViewerState(viewerState);
  }, [onViewerState, viewerState]);

  return null;
}

function ApiScopeProbe({
  onPendingSelection,
  onSetter,
  onViewerState,
}: {
  onPendingSelection: (pendingSelection: PendingSelection | null) => void;
  onSetter: (setter: Dispatch<SetStateAction<PendingSelection | null>>) => void;
  onViewerState: (viewerState: ViewerState) => void;
}) {
  return createElement(
    "div",
    { hidden: true },
    createElement(PdfViewerSelectionControllerBridge),
    createElement(SelectionProbe, { onPendingSelection, onSetter }),
    createElement(ViewerStateProbe, { onViewerState }),
  );
}

function renderApiScopeHarness({
  apiUrl,
  onPendingSelection,
  onSetter,
  onViewerState,
  queryClient,
}: {
  apiUrl: string;
  onPendingSelection: (pendingSelection: PendingSelection | null) => void;
  onSetter: (setter: Dispatch<SetStateAction<PendingSelection | null>>) => void;
  onViewerState: (viewerState: ViewerState) => void;
  queryClient: QueryClient;
}) {
  return createElement(
    QueryClientProvider,
    { client: queryClient },
    createElement(
      ApiScopeRouteHarness,
      { apiUrl },
      createElement(
        SelectionProvider,
        null,
        createElement(
          RouteBackedPdfViewerStateProvider,
          null,
          createElement(ApiScopeProbe, {
            onPendingSelection,
            onSetter,
            onViewerState,
          }),
        ),
      ),
    ),
  );
}

test("API scope reset through public provider state clears the pending PDF selection", async () => {
  const pendingSelectionSnapshots: Array<PendingSelection | null> = [];
  const viewerStateSnapshots: ViewerState[] = [];
  let setPendingSelection: Dispatch<
    SetStateAction<PendingSelection | null>
  > | null = null;

  const onPendingSelection = (pendingSelection: PendingSelection | null) => {
    pendingSelectionSnapshots.push(pendingSelection);
  };
  const onSetter = (
    setter: Dispatch<SetStateAction<PendingSelection | null>>,
  ) => {
    setPendingSelection = setter;
  };
  const onViewerState = (viewerState: ViewerState) => {
    viewerStateSnapshots.push(viewerState);
  };
  const queryClient = createApiScopeQueryClient();

  const view = render(
    renderApiScopeHarness({
      apiUrl: API_URL_A,
      onPendingSelection,
      onSetter,
      onViewerState,
      queryClient,
    }),
  );

  await waitFor(() => {
    assert.ok(setPendingSelection);
    assert.deepEqual(viewerStateSnapshots.at(-1)?.openDocumentIds, [
      DOCUMENT_ID,
    ]);
  });

  act(() => {
    setPendingSelection?.(selectionFixture());
  });

  await waitFor(() => {
    assert.equal(
      pendingSelectionSnapshots.at(-1)?.identity.viewerDocumentId,
      DOCUMENT_ID,
    );
  });

  act(() => {
    view.rerender(
      renderApiScopeHarness({
        apiUrl: API_URL_B,
        onPendingSelection,
        onSetter,
        onViewerState,
        queryClient,
      }),
    );
  });

  await waitFor(() => {
    assert.deepEqual(viewerStateSnapshots.at(-1)?.openDocumentIds, []);
  });
  await waitFor(() => {
    assert.equal(pendingSelectionSnapshots.at(-1), null);
  });
  queryClient.clear();
});
