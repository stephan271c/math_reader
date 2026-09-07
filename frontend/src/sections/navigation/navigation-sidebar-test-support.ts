import "@/test/dom-test-setup";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import assert from "node:assert/strict";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import {
  createElement,
  useCallback,
  useEffect,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { toast, type ToastT } from "sonner";

import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import type {
  ChatThreadSearchResultRead,
  ChatThreadSummaryRead,
} from "@/lib/api-client/types.gen";
import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread } from "@/lib/chat/types";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";
import {
  SessionCleanupProvider,
  type SessionCleanupActions,
} from "@/sections/chat/runtime/session-chat-runtime";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { PdfViewerAdapterRuntime } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-runtime";
import { PdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { PdfViewerUploadRuntime } from "@/sections/pdf-viewer/upload/pdf-viewer-upload-runtime";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";

const now = "2026-06-22T12:00:00.000Z";
type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};
const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;
const inertRuntimeActions: SessionCleanupActions = {
  detachProjectReaders: () => undefined,
  detachThreadReader: () => undefined,
};

function threadFixture(projectId: string, index: number): ChatThread {
  return {
    id: canonicalThreadId(`${projectId}-thread-${index}`),
    project_id: projectId,
    title: `Thread ${projectId} ${index}`,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function documentFixture(
  id: string,
  title: string,
): ProjectDocumentSummaryRead {
  return {
    id,
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
    title,
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry as ToastT;
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

interface InitialDataOptions {
  activeProjectId?: string;
  projectDocuments?: ProjectDocumentSummaryRead[];
  projects?: ProjectRead[];
  threads?: ChatThread[];
}

interface NavigationInitialData extends Omit<WorkspaceQueryFixture, "threads"> {
  assistantId: string;
  threads?: ChatThread[];
}

function initialData(options: InitialDataOptions = {}): NavigationInitialData {
  const {
    activeProjectId = "project-1",
    projectDocuments = [],
    projects = [{ id: "project-1", name: "Project 1" }],
  } = options;
  const threads = Object.hasOwn(options, "threads")
    ? options.threads
    : [threadFixture("project-1", 1)];

  return {
    activeProjectId,
    apiUrl: "http://api-a.test",
    assistantId: "assistant",
    projectDocuments,
    projects,
    threads,
  };
}

function SidebarSelectionScope({ children }: { children?: ReactNode }) {
  const { activeProjectId } = useWorkspaceScope();
  return createElement(
    WorkspaceSelectionScope,
    { projectId: activeProjectId },
    children,
  );
}

function SidebarHarness({
  initialData,
  initialSearchParams,
  onUrlUpdate,
  runtimeActions = inertRuntimeActions,
  withOverlayPortalContainer = false,
}: {
  initialData: NavigationInitialData;
  initialSearchParams: string;
  onUrlUpdate: (event: UrlUpdateEvent) => void;
  runtimeActions?: SessionCleanupActions;
  withOverlayPortalContainer?: boolean;
}) {
  const [queryClient] = useState(() => {
    const client = new QueryClient({
      defaultOptions: {
        mutations: { gcTime: Infinity, retry: false },
        queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
      },
    });
    installWorkspaceQueryFixture(client, initialData);
    return client;
  });
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const [adapterMounted, setAdapterMounted] = useState(false);
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- delay Nuqs memory until after its render-time mount reset.
    setAdapterMounted(true);
  }, []);

  const handleUrlUpdate = useCallback(
    (event: UrlUpdateEvent) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    [onUrlUpdate],
  );
  const navigationContent = createElement(
    WorkspaceScopeProvider,
    null,
    createElement(
      WorkspaceNavigationProvider,
      null,
      createElement(
        SidebarSelectionScope,
        null,
        createElement(
          SessionCleanupProvider,
          { actions: runtimeActions },
          createElement(
            ProjectActionsProvider,
            null,
            createElement(
              PdfViewerAdapterRuntime,
              null,
              createElement(
                PdfViewerUploadRuntime,
                null,
                createElement(
                  PdfViewerIdentityRuntime,
                  null,
                  createElement(NavigationSidebar, { onCollapse: () => {} }),
                ),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  const portalAwareNavigationContent = withOverlayPortalContainer
    ? createElement(
        OverlayPortalContainerContext.Provider,
        { value: overlayPortalContainer },
        navigationContent,
        createElement("div", {
          "data-testid": "overlay-portal-container",
          ref: setOverlayPortalContainer,
        }),
      )
    : navigationContent;

  return createElement(
    OptionalChildrenNuqsTestingAdapter,
    {
      hasMemory: adapterMounted,
      onUrlUpdate: handleUrlUpdate,
      resetUrlUpdateQueueOnMount: !adapterMounted,
      searchParams,
    },
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(
        SearchParamsContext.Provider,
        { value: searchParams },
        portalAwareNavigationContent,
      ),
    ),
  );
}

function installSidebarFetchMock({
  documentsByProject = {},
  projects,
  threadsByProject,
  onCreateProject,
  onDeleteProject,
  onRenameProject,
  onSearchRequest,
  onThreadRequest,
}: {
  documentsByProject?: Record<string, ProjectDocumentSummaryRead[]>;
  projects: ProjectRead[];
  threadsByProject: Record<string, ChatThread[]>;
  onCreateProject?: (name: string) => ProjectRead | void;
  onDeleteProject?: (projectId: string) => void;
  onRenameProject?: (
    projectId: string,
    name: string,
  ) => ProjectRead | Promise<ProjectRead | Response | void> | Response | void;
  onSearchRequest?: (
    url: URL,
    request: Request,
  ) =>
    | ChatThreadSearchResultRead[]
    | Promise<ChatThreadSearchResultRead[] | Response>
    | Response;
  onThreadRequest?: (url: URL) => void;
}) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(projects);
    }
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      const body = (await request.json()) as { name?: string };
      const name = body.name ?? "";
      const project =
        onCreateProject?.(name) ??
        ({ id: `project-${projects.length + 1}`, name } satisfies ProjectRead);
      projects.unshift(project);
      return Response.json(project, { status: 201 });
    }

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/search/threads"
    ) {
      const response = await onSearchRequest?.(url, request);
      return response instanceof Response
        ? response
        : Response.json(response ?? []);
    }

    const projectPathMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)$/,
    );
    if (projectPathMatch && request.method === "PATCH") {
      const projectId = projectPathMatch[1];
      const body = (await request.json()) as { name?: string };
      const name = body.name ?? "";
      const response = await onRenameProject?.(projectId, name);
      if (response instanceof Response) {
        return response;
      }
      if (response) {
        return Response.json(response);
      }
      return Response.json({ id: projectId, name });
    }
    if (projectPathMatch && request.method === "DELETE") {
      const projectId = projectPathMatch[1];
      onDeleteProject?.(projectId);
      return new Response(null, { status: 204 });
    }

    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      const projectId = url.pathname.split("/").at(-2) ?? "";
      return Response.json({
        items: documentsByProject[projectId] ?? [],
        next_cursor: null,
      });
    }

    const threadPathMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
    );
    if (request.method === "GET" && threadPathMatch) {
      onThreadRequest?.(url);
      const projectId = threadPathMatch[1];
      const offset = Number(url.searchParams.get("offset") ?? "0");
      const limit = Number(url.searchParams.get("limit") ?? "1000");
      return Response.json(
        (threadsByProject[projectId] ?? []).slice(offset, offset + limit).map(
          (thread) =>
            ({
              id: thread.id,
              project_id: thread.project_id,
              title: thread.title,
              updated_at: thread.updated_at,
            }) satisfies ChatThreadSummaryRead,
        ),
      );
    }

    const selectedThreadPathMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)$/,
    );
    if (request.method === "GET" && selectedThreadPathMatch) {
      const threadId = selectedThreadPathMatch[1];
      const thread = Object.values(threadsByProject)
        .flat()
        .find((item) => item.id === threadId);
      if (thread) {
        return Response.json(thread);
      }
      return Response.json(
        {
          error: {
            code: "chat_thread_not_found",
            message: "Thread not found",
            request_id: "req_thread_not_found",
          },
        },
        { status: 404 },
      );
    }

    return new Response("Unexpected request", { status: 500 });
  };
  return () => {
    globalThis.fetch = originalFetch;
  };
}

export {
  createDeferred,
  documentFixture,
  inertRuntimeActions,
  initialData,
  installSidebarFetchMock,
  lastToast,
  now,
  OptionalChildrenNuqsTestingAdapter,
  SidebarHarness,
  threadFixture,
};
