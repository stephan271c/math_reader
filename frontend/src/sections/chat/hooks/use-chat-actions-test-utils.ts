import { type TestContext } from "node:test";
import { createElement, useEffect, useState, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import type { PdfViewerActionsContextValue } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { PdfCurrentContext } from "@/sections/pdf-viewer/pdf-current-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { PdfViewerActionsContext } from "@/providers/PdfViewer";
import { useProject, useProjectWorkspaceSync } from "@/providers/Project";
import { seedInitialWorkspaceQueryData } from "@/providers/query-client-provider";
import {
  useChatActions,
  type ChatActions,
} from "@/sections/chat/hooks/use-chat-actions";

export const apiUrl = "http://api.test";
export const now = "2026-06-27T12:00:00.000Z";

export type Deferred<T> = {
  promise: Promise<T>;
  reject: (reason?: unknown) => void;
  resolve: (value: T | PromiseLike<T>) => void;
};

export type ProjectControls = {
  setProjectId: (projectId: string) => void;
};

export type RouteControls = {
  setApiUrl: (nextApiUrl: string) => void;
  setThreadId: (nextThreadId: string | null) => void;
};

export type RuntimeControls = {
  edit: ChatActions["edit"];
  rerun: ChatActions["rerun"];
  stop: ChatActions["stop"];
  submit: ChatActions["submit"];
};

export type RuntimeSnapshot = {
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
};

export function createDeferred<T>(): Deferred<T> {
  let resolve!: Deferred<T>["resolve"];
  let reject!: Deferred<T>["reject"];
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

export function requireRuntimeControls(
  controls: RuntimeControls | null,
): RuntimeControls {
  if (!controls) {
    throw new Error("Runtime controls were not captured.");
  }
  return controls;
}

export function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

export function threadFixture(id: string, projectId: string): ChatThread {
  return {
    created_at: now,
    id,
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
  };
}

export function humanMessage(id: string, text: string): Message {
  return {
    id,
    parts: [{ type: "text", text }],
    role: "user",
  };
}

export function assistantMessage(id: string, text: string): Message {
  return {
    id,
    parts: [{ type: "text", text, state: "done" }],
    role: "assistant",
  };
}

export function uiStream(chunks: string[]): Response {
  return new Response(chunks.join(""), {
    headers: {
      "content-type": "text/event-stream",
      "x-vercel-ai-ui-message-stream": "v1",
    },
  });
}

export function finishedUiStream(
  assistantMessageId = "assistant-stream",
): Response {
  return uiStream([
    `data: {"type":"start","messageId":"${assistantMessageId}"}\n\n`,
    'data: {"type":"text-start","id":"text-1"}\n\n',
    'data: {"type":"text-delta","id":"text-1","delta":"Hello"}\n\n',
    'data: {"type":"text-delta","id":"text-1","delta":" stream"}\n\n',
    'data: {"type":"text-end","id":"text-1"}\n\n',
    'data: {"type":"finish","finishReason":"stop"}\n\n',
    "data: [DONE]\n\n",
  ]);
}

export function emptyUiStream(): Response {
  return uiStream([
    'data: {"type":"finish","finishReason":"stop"}\n\n',
    "data: [DONE]\n\n",
  ]);
}

export function messageText(message: Message | undefined): string {
  return message
    ? message.parts
        .filter(
          (part): part is { type: "text"; text: string } =>
            part.type === "text",
        )
        .map((part) => part.text)
        .join("")
    : "";
}

export function runContext(projectId: string): ChatRunContext {
  return {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
    project_id: projectId,
    selection: null,
  };
}

export function initialWorkspaceData(
  activeProjectId: string,
  threads: ChatThread[] = [],
): InitialWorkspaceData {
  return {
    activeProjectId,
    apiUrl,
    assistantId: "assistant-1",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [projectFixture("project-1"), projectFixture("project-2")],
    requestedProjectId: activeProjectId,
    threads,
  };
}

export const pdfViewerActions: PdfViewerActionsContextValue = {
  activateDocument: () => {},
  backendDocumentIdForViewerId: () => null,
  clearDocumentHighlights: () => {},
  closeDocument: async () => {},
  getCurrentPdfContext: () => ({
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
  }),
  getPageContentBounds: () => null,
  getPageRectContentPosition: () => null,
  getViewerLayoutElements: () => null,
  getViewerLayoutMutationTarget: () => null,
  highlightBackendDocumentRegions: async () => {},
  isDocumentOpen: () => false,
  openDocument: async () => {},
  openLocalDocument: async () => {},
  retryUpload: () => {},
  setDocumentCurrentPage: () => {},
  subscribeToPdfViewportChanges: () => () => {},
};

export function defaultFetchResponse(request: Request): Response | null {
  const url = new URL(request.url);
  if (request.method === "GET" && url.pathname === "/api/v1/projects") {
    return Response.json([
      projectFixture("project-1"),
      projectFixture("project-2"),
    ]);
  }
  if (
    request.method === "GET" &&
    /^\/api\/v1\/projects\/[^/]+\/documents$/.test(url.pathname)
  ) {
    return Response.json([]);
  }
  if (
    request.method === "GET" &&
    /^\/api\/v1\/projects\/[^/]+\/chat\/threads$/.test(url.pathname)
  ) {
    return Response.json([]);
  }
  return null;
}

export function installFetchMock(
  t: TestContext,
  handler: (request: Request) => Promise<Response> | Response,
): void {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return handler(request);
  };
}

function ProjectProbe({
  onControls,
}: {
  onControls: (controls: ProjectControls) => void;
}) {
  const project = useProject();

  useEffect(() => {
    onControls({ setProjectId: project.setProjectId });
  }, [onControls, project.setProjectId]);

  return null;
}

function RouteProbe({
  onControls,
}: {
  onControls: (controls: RouteControls) => void;
}) {
  const [, setApiUrl] = useQueryState("apiUrl");
  const [, setThreadId] = useQueryState("threadId");

  useEffect(() => {
    onControls({
      setApiUrl: (nextApiUrl) => {
        void setApiUrl(nextApiUrl);
      },
      setThreadId: (nextThreadId) => {
        void setThreadId(nextThreadId);
      },
    });
  }, [onControls, setApiUrl, setThreadId]);

  return null;
}

function ChatActionsProbe({
  onControls,
  onSnapshot = () => {},
}: {
  onControls: (controls: RuntimeControls) => void;
  onSnapshot?: (snapshot: RuntimeSnapshot) => void;
}) {
  const chatActions = useChatActions();

  useEffect(() => {
    onControls({
      edit: chatActions.edit,
      rerun: chatActions.rerun,
      stop: chatActions.stop,
      submit: chatActions.submit,
    });
  }, [
    chatActions.edit,
    chatActions.rerun,
    chatActions.stop,
    chatActions.submit,
    onControls,
  ]);

  useEffect(() => {
    onSnapshot({
      error: chatActions.error,
      isLoading: chatActions.isLoading,
      messages: chatActions.messages,
    });
  }, [
    chatActions.error,
    chatActions.isLoading,
    chatActions.messages,
    onSnapshot,
  ]);

  return null;
}

export function ChatRuntimeTestHarness({
  children,
  initialSearchParams,
  onUrlUpdate = () => {},
  pdfActions = pdfViewerActions,
  queryClient,
}: {
  children?: ReactNode;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfActions?: PdfViewerActionsContextValue;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  // eslint-disable-next-line react/no-children-prop
  return createElement(NuqsTestingAdapter, {
    children: createElement(
      QueryClientProvider,
      {
        client: queryClient,
      },
      createElement(
        SearchParamsContext.Provider,
        {
          value: searchParams,
        },
        createElement(
          VisibleRuntimeFragment,
          null,
          createElement(ProjectWorkspaceSyncProbe),
          createElement(
            PdfCurrentContext.Provider,
            {
              value: {
                getCurrentPdfContext: pdfActions.getCurrentPdfContext,
              },
            },
            createElement(
              PdfViewerHighlightContext.Provider,
              {
                value: {
                  clearDocumentHighlights:
                    pdfActions.clearDocumentHighlights,
                  highlightBackendDocumentRegions:
                    pdfActions.highlightBackendDocumentRegions,
                },
              },
              createElement(
                PdfViewerActionsContext.Provider,
                {
                  value: pdfActions,
                },
                children,
              ),
            ),
          ),
        ),
      ),
    ),
    hasMemory: true,
    onUrlUpdate: (event) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    searchParams,
  });
}

function ProjectWorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

export function createQueryClient(
  initialData: InitialWorkspaceData,
): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  seedInitialWorkspaceQueryData(queryClient, initialData);
  return queryClient;
}

export function renderRuntime({
  initialData,
  initialSearchParams,
  onRuntimeControls,
  onRuntimeSnapshot,
  onProjectControls = () => {},
  onRouteControls = () => {},
  onUrlUpdate = () => {},
  pdfActions = pdfViewerActions,
  queryClient,
}: {
  initialData: InitialWorkspaceData;
  initialSearchParams: string;
  onRuntimeControls: (controls: RuntimeControls) => void;
  onRuntimeSnapshot?: (snapshot: RuntimeSnapshot) => void;
  onProjectControls?: (controls: ProjectControls) => void;
  onRouteControls?: (controls: RouteControls) => void;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfActions?: PdfViewerActionsContextValue;
  queryClient: QueryClient;
}) {
  return render(
    createElement(
      ChatRuntimeTestHarness,
      {
        initialSearchParams,
        onUrlUpdate,
        pdfActions,
        queryClient,
      },
      createElement(
        RuntimeTestFragment,
        null,
        createElement(ProjectProbe, { onControls: onProjectControls }),
        createElement(RouteProbe, { onControls: onRouteControls }),
        createElement(ChatActionsProbe, {
          onControls: onRuntimeControls,
          onSnapshot: onRuntimeSnapshot,
        }),
      ),
    ),
  );
}

export function RuntimeTestFragment({ children }: { children: ReactNode }) {
  return createElement("div", { hidden: true }, children);
}

function VisibleRuntimeFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}
