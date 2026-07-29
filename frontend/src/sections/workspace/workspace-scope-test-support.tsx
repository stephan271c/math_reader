import "@/test/dom-test-setup";

/* eslint-disable react-refresh/only-export-components -- this test support module intentionally exports fixtures and probe components. */

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import {
  createElement,
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";

import type { DocumentRead, ProjectRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread } from "@/lib/chat/types";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePdfWorkspaceSync } from "@/sections/pdf-viewer/workspace/use-pdf-workspace-sync";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import {
  WorkspaceNavigationProvider,
  useWorkspaceNavigation,
} from "./workspace-navigation";
import { WorkspaceScopeProvider, useWorkspaceScope } from "./workspace-scope";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & { children?: ReactNode };

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

const API_URL = "http://api.test";
const now = "2026-07-04T12:00:00.000Z";

type ScopeSnapshot = {
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  hasDocumentIdsQuery: boolean;
  loading: boolean;
  projectDocumentIds: string[];
  projectDocumentsFailed: boolean;
  projectDocumentsRetry: (() => boolean) | null;
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectIds: string[];
  projectsLoaded: boolean;
  requestedProjectId: string;
  selectedThreadAuthoritative: boolean;
  selectedThreadErrorCode: string | null;
  selectedThreadId: string | null;
  selectedThreadProjectId: string | null;
  selectedThreadWorkspaceLoaded: boolean;
  selectedThreadWorkspaceOpenDocumentIds: string[] | null;
  threadId: string | null;
};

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

function threadFixture(
  id: string,
  projectId: string,
  workspaceState: ChatThread["workspaceState"] = {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
    schemaVersion: 1,
  },
): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(id),
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState,
  };
}

function createQueryClient(initialData?: WorkspaceQueryFixture): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  if (initialData) {
    installWorkspaceQueryFixture(queryClient, initialData);
  }
  return queryClient;
}

function initialData({
  projectDocuments = [documentFixture("doc-active")],
  projects = [projectFixture("project-1"), projectFixture("project-2")],
}: {
  projectDocuments?: DocumentRead[] | null;
  projects?: ProjectRead[];
} = {}): WorkspaceQueryFixture {
  const documentData = projectDocuments === null ? {} : { projectDocuments };
  return {
    activeProjectId: "project-1",
    apiUrl: API_URL,
    ...documentData,
    projects,
  };
}

function WorkspaceScopeHarness({
  applyUrlUpdates = true,
  children,
  initialSearchParams,
  onUrlUpdate = () => undefined,
  queryClient,
}: {
  applyUrlUpdates?: boolean;
  children?: ReactNode;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const [adapterMounted, setAdapterMounted] = useState(false);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- delay Nuqs memory until after its render-time mount reset.
    setAdapterMounted(true);
  }, []);

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );
  return createElement(
    OptionalChildrenNuqsTestingAdapter,
    {
      hasMemory: adapterMounted && applyUrlUpdates,
      onUrlUpdate: (event) => {
        if (applyUrlUpdates) {
          setSearchParams(new URLSearchParams(event.searchParams));
        }
        onUrlUpdate(event);
      },
      resetUrlUpdateQueueOnMount: !adapterMounted && applyUrlUpdates,
      searchParams,
    },
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(
        SearchParamsContext.Provider,
        { value: searchParams },
        createElement(
          WorkspaceScopeProvider,
          null,
          createElement(WorkspaceNavigationProvider, null, children),
        ),
      ),
    ),
  );
}

function ScopeProbe({
  onSnapshot,
}: {
  onSnapshot: (snapshot: ScopeSnapshot) => void;
}) {
  const scope = useWorkspaceScope();

  useEffect(() => {
    const selectedThreadErrorCode =
      typeof scope.selectedThreadError === "object" &&
      scope.selectedThreadError !== null &&
      "code" in scope.selectedThreadError &&
      typeof scope.selectedThreadError.code === "string"
        ? scope.selectedThreadError.code
        : null;
    onSnapshot({
      activeProjectId: scope.activeProjectId,
      apiUrl: scope.apiUrl,
      documentIds: scope.documentIds,
      hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
      loading: scope.loading,
      projectDocumentIds: scope.projectDocuments.map((document) => document.id),
      projectDocumentsFailed: scope.projectDocumentsFailure !== null,
      projectDocumentsRetry: scope.projectDocumentsFailure?.retry ?? null,
      projectDocumentsReadyForWorkspaceSync:
        scope.projectDocumentsReadyForWorkspaceSync,
      projectIds: scope.projects.map((project) => project.id),
      projectsLoaded: scope.projectsLoaded,
      requestedProjectId: scope.requestedProjectId,
      selectedThreadAuthoritative: scope.selectedThreadAuthoritative,
      selectedThreadErrorCode,
      selectedThreadId: scope.selectedThread?.id ?? null,
      selectedThreadProjectId: scope.selectedThread?.project_id ?? null,
      selectedThreadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
      selectedThreadWorkspaceOpenDocumentIds:
        scope.selectedThreadWorkspace.workspaceState?.openDocumentIds ?? null,
      threadId: scope.threadId,
    });
  }, [onSnapshot, scope]);

  return null;
}

function installFetchMock(
  handler: (request: Request) => Promise<Response> | Response,
) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return handler(request);
  };
  return () => {
    globalThis.fetch = originalFetch;
  };
}

function errorResponse(code: string, status: number): Response {
  return Response.json(
    {
      error: {
        code,
        message: code,
        request_id: `req_${code}`,
      },
    },
    { status },
  );
}

function viewerStateWithOpenThreadDocuments(): ViewerState {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["local-viewer-doc", "backend-doc"],
    documents: {
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        viewerId: "local-viewer-doc",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

function PdfWorkspaceScopeProbe({
  onOpenDocument,
}: {
  onOpenDocument: (documentId: string) => void;
}) {
  const scope = useWorkspaceScope();
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({
      apiUrl: scope.apiUrl,
      projectId: scope.activeProjectId,
      threadId: scope.threadId,
    }),
    [scope.activeProjectId, scope.apiUrl, scope.threadId],
  );
  const viewerState = useMemo(() => viewerStateWithOpenThreadDocuments(), []);
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({}),
        getViewerState: () => viewerState,
      }),
    [viewerState],
  );

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    currentPageByDocument: {
      "backend-doc": 2,
      "local-viewer-doc": 10,
    },
    getViewerSnapshot: () => ({
      viewerState,
      currentPageByDocument: {
        "backend-doc": 2,
        "local-viewer-doc": 10,
      },
    }),
    hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
    openDocument: async (document) => {
      onOpenDocument(document.id);
    },
    projectDocuments: scope.projectDocuments,
    projectDocumentsReadyForWorkspaceSync:
      scope.projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    selectedDocumentIds: scope.documentIds,
    setSelectedDocumentIds: () => undefined,
    threadWorkspace: scope.selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState,
  });
  return null;
}

function DeferredPdfDocumentRouteSyncProbe({
  onCaptureDocumentRouteWrite,
  onSelectProjectThread,
}: {
  onCaptureDocumentRouteWrite: (write: () => Promise<void>) => void;
  onSelectProjectThread: (
    selectProjectThread: (projectId: string, threadId: string) => Promise<void>,
  ) => void;
}) {
  const scope = useWorkspaceScope();
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({
      apiUrl: scope.apiUrl,
      projectId: scope.activeProjectId,
      threadId: scope.threadId,
    }),
    [scope.activeProjectId, scope.apiUrl, scope.threadId],
  );
  const navigation = useWorkspaceNavigation();
  const viewerState = useMemo<ViewerState>(
    () => ({
      activeDocumentId: "doc-active",
      openDocumentIds: ["doc-active"],
      documents: {
        "doc-active": createProjectViewerDocumentSnapshot({
          error: null,
          id: "doc-active",
          name: "Active.pdf",
          status: "loaded",
        }),
      },
    }),
    [],
  );
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({}),
        getViewerState: () => viewerState,
      }),
    [viewerState],
  );
  const setSelectedDocumentIds = useCallback(
    (input: { documentIds: string[]; visibleScope: VisibleWorkspaceScope }) => {
      onCaptureDocumentRouteWrite(() =>
        navigation.setSelectedDocumentIds(input),
      );
    },
    [navigation, onCaptureDocumentRouteWrite],
  );

  useEffect(() => {
    onSelectProjectThread(navigation.selectProjectThread);
  }, [navigation.selectProjectThread, onSelectProjectThread]);

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    currentPageByDocument: {},
    getViewerSnapshot: () => ({
      viewerState,
      currentPageByDocument: {},
    }),
    hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
    openDocument: async () => undefined,
    projectDocuments: scope.projectDocuments,
    projectDocumentsReadyForWorkspaceSync:
      scope.projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    selectedDocumentIds: scope.documentIds,
    setSelectedDocumentIds,
    threadWorkspace: scope.selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState,
  });

  return null;
}

function NavigationCommandProbe({
  onSelectProjectThread,
}: {
  onSelectProjectThread: (
    selectProjectThread: (projectId: string, threadId: string) => Promise<void>,
  ) => void;
}) {
  const navigation = useWorkspaceNavigation();

  useEffect(() => {
    onSelectProjectThread(navigation.selectProjectThread);
  }, [navigation.selectProjectThread, onSelectProjectThread]);

  return null;
}

function NavigationCommandsProbe({
  onCommands,
}: {
  onCommands: (commands: ReturnType<typeof useWorkspaceNavigation>) => void;
}) {
  const navigation = useWorkspaceNavigation();

  useEffect(() => {
    onCommands(navigation);
  }, [navigation, onCommands]);

  return null;
}

export {
  API_URL,
  DeferredPdfDocumentRouteSyncProbe,
  NavigationCommandProbe,
  NavigationCommandsProbe,
  PdfWorkspaceScopeProbe,
  ScopeProbe,
  WorkspaceScopeHarness,
  createQueryClient,
  documentFixture,
  errorResponse,
  initialData,
  installFetchMock,
  now,
  projectFixture,
  threadFixture,
  viewerStateWithOpenThreadDocuments,
};
export type { ScopeSnapshot };
