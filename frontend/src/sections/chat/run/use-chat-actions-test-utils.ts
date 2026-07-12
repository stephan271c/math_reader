import { type TestContext } from "node:test";
import assert from "node:assert/strict";
import {
  createElement,
  useCallback,
  useEffect,
  useLayoutEffect,
  useState,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { DocumentChatAnchorRead, ProjectRead } from "@/lib/backend-api";
import type { ChatMessageRead } from "@/lib/api-client/types.gen";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type {
  ChatMessageSelection,
  ChatThread,
  Message,
} from "@/lib/chat-types";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import {
  PdfCurrentContext,
  type PdfCurrentContextValue,
} from "@/sections/pdf-viewer/pdf-current-context";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  ProjectActionsProvider,
  useProjectActions,
} from "@/hooks/use-project-actions";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import {
  useChatActions,
  type ChatActions,
} from "@/sections/chat/run/use-chat-actions";
import {
  ChatRunBackendTransitionBoundary,
  ChatRunRegistryProvider,
  useChatRunRegistryCommands,
  type ChatRunRegistryCommands,
} from "@/sections/chat/run/active-chat-run";
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceHandoffCaptureRef } from "@/sections/chat/run/chat-action-controller-context";
import { queryKeys } from "@/lib/query-keys";
import { projectThreadsFromCachedQueryData } from "@/lib/thread-list-cache";
import { createNewThreadWorkspaceHandoff } from "@/lib/thread-workspace-state";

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

export type ThreadNavigationHandler = (
  nextThreadId: string,
  commit: (nextThreadId: string) => Promise<unknown>,
) => Promise<unknown>;

export type RuntimeControls = {
  edit: ChatActions["edit"];
  fork: ChatActions["fork"];
  rerun: ChatActions["rerun"];
  retryResponse: ChatActions["retryResponse"];
  resetForNewChat: ChatActions["resetForNewChat"];
  stop: ChatActions["stop"];
  submit: ChatActions["submit"];
};

export type RunRetirementControls = Pick<
  ChatRunRegistryCommands,
  "retireRunsForProject" | "retireRunsForThread"
>;

export type RunRegistryTestControls = RunRetirementControls &
  Pick<ChatRunRegistryCommands, "settleThreadRun" | "tryStartThreadRun">;

export type RuntimeSnapshot = {
  canRetryResponse: boolean;
  canStop: boolean;
  error: Error | null;
  isBusy: boolean;
  isLoading: boolean;
  interruptedResponse: ChatActions["interruptedResponse"];
  messages: Message[];
};

export type StreamRequestRecord = {
  path: string;
  signal: AbortSignal;
};

export type PublicRuntimeCapture = {
  currentSearchParams: URLSearchParams;
  projectControls: ProjectControls | null;
  restoredTexts: string[];
  routeControls: RouteControls | null;
  runRegistry: RunRegistryTestControls | null;
  runtimeControls: RuntimeControls | null;
  snapshots: RuntimeSnapshot[];
};

export type AnchorTextOffsets = { start: number; end: number };

export type SelectedRunSelectionOptions = {
  pageIndex?: number;
  selectedText?: string;
  sentenceIndices?: number[] | null;
  sourceOffsets?: AnchorTextOffsets | null;
};

export type SelectedRunContextOptions = SelectedRunSelectionOptions & {
  documentId?: string;
  projectId?: string;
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
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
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

export function chatMessageReadFixture({
  content,
  id,
  metadataJson = null,
  role,
  threadId = "thread-1",
}: {
  content: string;
  id: string;
  metadataJson?: ChatMessageRead["metadata_json"];
  role: ChatMessageRead["role"];
  threadId?: string;
}): ChatMessageRead {
  return {
    content,
    created_at: now,
    id,
    metadata_json: metadataJson,
    role,
    thread_id: threadId,
    updated_at: now,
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

export function selectedRunContext({
  documentId = "doc-1",
  pageIndex = 0,
  projectId = "project-1",
  selectedText = "selected first prompt",
  sentenceIndices = [2],
  sourceOffsets = { start: 5, end: 18 },
}: SelectedRunContextOptions = {}): ChatRunContext {
  return {
    ...runContext(projectId),
    selection: {
      document_id: documentId,
      pages: [{ page_index: pageIndex, rects: [] }],
      sentence_indices: sentenceIndices,
      source_offsets: sourceOffsets,
      text: selectedText,
    },
  };
}

export function storedSelectionFixture(
  options: SelectedRunContextOptions = {},
): ChatMessageSelection {
  const selection = selectedRunContext(options).selection;
  if (!selection) {
    throw new Error("Stored selection fixture requires a selection.");
  }
  return {
    ...selection,
    pages: selection.pages.map((page) => ({
      ...page,
      rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }],
    })),
  };
}

export function initialWorkspaceData(
  activeProjectId: string,
  threads: ChatThread[] = [],
): WorkspaceQueryFixture {
  return {
    activeProjectId,
    apiUrl,
    projectDocuments: [],
    projects: [projectFixture("project-1"), projectFixture("project-2")],
    threads,
  };
}

function defaultChatSearchParams(
  overrides: Record<string, string | null | undefined> = {},
): URLSearchParams {
  const searchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });

  for (const [key, value] of Object.entries(overrides)) {
    if (value == null) {
      searchParams.delete(key);
    } else {
      searchParams.set(key, value);
    }
  }

  return searchParams;
}

export function createPublicRuntimeCapture(
  initialSearchParams: URLSearchParams = defaultChatSearchParams(),
): PublicRuntimeCapture {
  return {
    currentSearchParams: new URLSearchParams(initialSearchParams),
    projectControls: null,
    restoredTexts: [],
    routeControls: null,
    runRegistry: null,
    runtimeControls: null,
    snapshots: [],
  };
}

export const currentPdfContextValue: PdfCurrentContextValue = {
  getCurrentPdfContext: () => ({
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
  }),
};

export const pdfHighlightContextValue: PdfViewerHighlightContextValue = {
  clearDocumentHighlights: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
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
  if (
    request.method === "DELETE" &&
    /^\/api\/v1\/projects\/[^/]+\/chat\/threads\/[^/]+$/.test(url.pathname)
  ) {
    return new Response(null, { status: 204 });
  }
  const threadMatch = url.pathname.match(/^\/api\/v1\/chat\/threads\/([^/]+)$/);
  if (request.method === "GET" && threadMatch) {
    return Response.json(threadFixture(threadMatch[1], "project-1"));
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

export function streamRequestRecord(request: Request): StreamRequestRecord {
  return {
    path: new URL(request.url).pathname,
    signal: request.signal,
  };
}

function ProjectProbe({
  onControls,
}: {
  onControls: (controls: ProjectControls) => void;
}) {
  const { selectProject } = useProjectActions();

  useEffect(() => {
    onControls({
      setProjectId: (projectId) => {
        void selectProject(projectId);
      },
    });
  }, [onControls, selectProject]);

  return null;
}

function RouteProbe({
  onControls,
}: {
  onControls: (controls: RouteControls) => void;
}) {
  const [, setApiUrl] = useQueryState("apiUrl");
  const { setProjectScopedRouteState } = useWorkspaceRouteState();

  useEffect(() => {
    onControls({
      setApiUrl: (nextApiUrl) => {
        void setApiUrl(nextApiUrl);
      },
      setThreadId: (nextThreadId) => {
        void setProjectScopedRouteState({ threadId: nextThreadId });
      },
    });
  }, [onControls, setApiUrl, setProjectScopedRouteState]);

  return null;
}

export function ChatActionsProbe({
  captureWorkspaceState,
  onControls,
  onLayout,
  onRestoreSubmittedText,
  onSnapshot = () => {},
}: {
  captureWorkspaceState?: () => ChatThreadWorkspaceStateUpdateForApi | null;
  onControls: (controls: RuntimeControls) => void;
  onLayout?: (threadId: string | null) => void;
  onRestoreSubmittedText?: (text: string) => void;
  onSnapshot?: (snapshot: RuntimeSnapshot) => void;
}) {
  const { activeProjectId, apiUrl, threadId } = useWorkspaceScope();
  const captureWorkspaceHandoffRef = useWorkspaceHandoffCaptureRef();
  const captureWorkspaceHandoff = useCallback(() => {
    if (threadId) {
      return null;
    }
    return createNewThreadWorkspaceHandoff({
      scope: {
        apiUrl,
        projectId: activeProjectId,
        threadId: null,
      },
      payload: captureWorkspaceState?.() ?? null,
    });
  }, [activeProjectId, apiUrl, captureWorkspaceState, threadId]);
  const chatActions = useChatActions({
    apiUrl,
    projectId: activeProjectId,
    threadId,
  });

  useLayoutEffect(() => {
    captureWorkspaceHandoffRef.current = captureWorkspaceHandoff;
    return () => {
      captureWorkspaceHandoffRef.current = null;
    };
  }, [captureWorkspaceHandoff, captureWorkspaceHandoffRef]);

  useEffect(() => {
    if (chatActions.draft) {
      onRestoreSubmittedText?.(chatActions.draft);
    }
  }, [chatActions.draft, onRestoreSubmittedText]);

  useLayoutEffect(() => {
    onLayout?.(threadId);
  }, [onLayout, threadId]);

  useEffect(() => {
    onControls({
      edit: chatActions.edit,
      fork: chatActions.fork,
      rerun: chatActions.rerun,
      retryResponse: chatActions.retryResponse,
      resetForNewChat: chatActions.resetForNewChat,
      stop: chatActions.stop,
      submit: chatActions.submit,
    });
  }, [
    chatActions.edit,
    chatActions.fork,
    chatActions.rerun,
    chatActions.retryResponse,
    chatActions.resetForNewChat,
    chatActions.stop,
    chatActions.submit,
    onControls,
  ]);

  useEffect(() => {
    onSnapshot({
      canRetryResponse: chatActions.canRetryResponse,
      canStop: chatActions.canStop,
      error: chatActions.error,
      isBusy: chatActions.isBusy,
      isLoading: chatActions.isLoading,
      interruptedResponse: chatActions.interruptedResponse,
      messages: chatActions.messages,
    });
  }, [
    chatActions.canRetryResponse,
    chatActions.canStop,
    chatActions.error,
    chatActions.isBusy,
    chatActions.isLoading,
    chatActions.interruptedResponse,
    chatActions.messages,
    onSnapshot,
  ]);

  return null;
}

function ChatRunRegistryProbe({
  onControls,
}: {
  onControls: (controls: RunRegistryTestControls) => void;
}) {
  const {
    retireRunsForProject,
    retireRunsForThread,
    settleThreadRun,
    tryStartThreadRun,
  } = useChatRunRegistryCommands();

  useEffect(() => {
    onControls({
      retireRunsForProject,
      retireRunsForThread,
      settleThreadRun,
      tryStartThreadRun,
    });
  }, [
    onControls,
    retireRunsForProject,
    retireRunsForThread,
    settleThreadRun,
    tryStartThreadRun,
  ]);

  return null;
}

function WorkspaceChatRunRegistry({ children }: { children: ReactNode }) {
  const { apiUrl: currentApiUrl } = useWorkspaceScope();

  return createElement(
    ChatRunRegistryProvider,
    null,
    createElement(
      ChatRunBackendTransitionBoundary,
      { apiUrl: currentApiUrl },
      children,
    ),
  );
}

export function ChatRuntimeTestHarness({
  children,
  currentPdfContext = currentPdfContextValue,
  initialSearchParams,
  onChatThreadNavigation,
  onUrlUpdate = () => {},
  pdfHighlights = pdfHighlightContextValue,
  queryClient,
  withWorkspaceNavigationProvider = true,
}: {
  children?: ReactNode;
  currentPdfContext?: PdfCurrentContextValue;
  initialSearchParams: string;
  onChatThreadNavigation?: ThreadNavigationHandler;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfHighlights?: PdfViewerHighlightContextValue;
  queryClient: QueryClient;
  withWorkspaceNavigationProvider?: boolean;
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

  const runtimeChildren = createElement(
    PdfCurrentContext.Provider,
    {
      value: currentPdfContext,
    },
    createElement(
      PdfViewerHighlightContext.Provider,
      {
        value: pdfHighlights,
      },
      children,
    ),
  );
  const navigationChildren = withWorkspaceNavigationProvider
    ? createElement(
        WorkspaceNavigationProvider,
        {
          onChatThreadNavigation: onChatThreadNavigation
            ? (nextThreadId: string, commit: () => Promise<void>) =>
                onChatThreadNavigation(nextThreadId, () => commit())
            : undefined,
        },
        createElement(ProjectActionsProvider, null, runtimeChildren),
      )
    : runtimeChildren;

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
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(WorkspaceChatRunRegistry, null, navigationChildren),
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

export function createQueryClient(
  initialData: WorkspaceQueryFixture,
): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  installWorkspaceQueryFixture(queryClient, initialData);
  return queryClient;
}

export function renderCapturedRuntime({
  capture,
  captureWorkspaceState,
  currentPdfContext = currentPdfContextValue,
  initialData,
  initialSearchParams = defaultChatSearchParams(),
  onChatThreadNavigation,
  pdfHighlights = pdfHighlightContextValue,
  queryClient,
}: {
  capture: PublicRuntimeCapture;
  captureWorkspaceState?: () => ChatThreadWorkspaceStateUpdateForApi | null;
  currentPdfContext?: PdfCurrentContextValue;
  initialData: WorkspaceQueryFixture;
  initialSearchParams?: URLSearchParams;
  onChatThreadNavigation?: ThreadNavigationHandler;
  pdfHighlights?: PdfViewerHighlightContextValue;
  queryClient: QueryClient;
}) {
  return renderRuntime({
    currentPdfContext,
    initialData,
    initialSearchParams: initialSearchParams.toString(),
    onProjectControls: (controls) => {
      capture.projectControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      capture.restoredTexts.push(text);
    },
    onRouteControls: (controls) => {
      capture.routeControls = controls;
    },
    onRunRegistry: (controls) => {
      capture.runRegistry = controls;
    },
    onRuntimeControls: (controls) => {
      capture.runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      capture.snapshots.push(snapshot);
    },
    captureWorkspaceState,
    onChatThreadNavigation,
    onUrlUpdate: (event) => {
      capture.currentSearchParams = new URLSearchParams(event.searchParams);
    },
    pdfHighlights,
    queryClient,
  });
}

export async function waitForRuntimeControls(
  capture: PublicRuntimeCapture,
  options: { project?: boolean; route?: boolean } = {},
): Promise<void> {
  await waitFor(() => {
    assert.ok(capture.runtimeControls);
    if (options.project) {
      assert.ok(capture.projectControls);
    }
    if (options.route) {
      assert.ok(capture.routeControls);
    }
  });
}

export async function submitNewThreadMessageAndWaitForPending(
  capture: PublicRuntimeCapture,
  message: Message,
  context: ChatRunContext,
): Promise<void> {
  await act(async () => {
    capture.runtimeControls?.submit(message, context);
  });

  await waitFor(() => {
    assert.equal(capture.snapshots.at(-1)?.isBusy, true);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
}

export async function switchToThreadAndWaitForMessages(
  capture: PublicRuntimeCapture,
  threadId: string,
  expectedMessageIds: string[],
): Promise<void> {
  await act(async () => {
    capture.routeControls?.setThreadId(threadId);
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), threadId);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      expectedMessageIds,
    );
  });
}

function threadMessageIds(
  queryClient: QueryClient,
  threadId: string,
  cacheApiUrl = apiUrl,
): string[] | undefined {
  return queryClient
    .getQueryData<Message[]>(queryKeys.threadMessages(cacheApiUrl, threadId))
    ?.map((message) => message.id);
}

export function assertThreadMessageIds(
  queryClient: QueryClient,
  threadId: string,
  expectedMessageIds: string[],
  cacheApiUrl = apiUrl,
): void {
  assert.deepEqual(
    threadMessageIds(queryClient, threadId, cacheApiUrl),
    expectedMessageIds,
  );
}

export function assertThreadCacheMissing(
  queryClient: QueryClient,
  threadId: string,
  cacheApiUrl = apiUrl,
): void {
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(cacheApiUrl, threadId)),
    undefined,
  );
}

export function assertDocumentChatAnchorCache(
  queryClient: QueryClient,
  expectedAnchors: DocumentChatAnchorRead[],
  cacheApiUrl = apiUrl,
  documentId = "doc-1",
): void {
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.documentChatAnchors(cacheApiUrl, documentId),
    ),
    expectedAnchors,
  );
}

export function assertDocumentChatAnchorCacheMissing(
  queryClient: QueryClient,
  cacheApiUrl = apiUrl,
  documentId = "doc-1",
): void {
  assert.equal(
    queryClient.getQueryData(
      queryKeys.documentChatAnchors(cacheApiUrl, documentId),
    ),
    undefined,
  );
}

export function assertProjectThreadAbsent(
  queryClient: QueryClient,
  projectId: string,
  threadId: string,
  cacheApiUrl = apiUrl,
): void {
  const projectThreadCaches = queryClient.getQueriesData<unknown>({
    queryKey: queryKeys.projectThreadsRoot(cacheApiUrl, projectId),
  });
  assert.ok(projectThreadCaches.length > 0);
  assert.equal(
    projectThreadCaches.some(([, cachedData]) =>
      projectThreadsFromCachedQueryData(cachedData).some(
        (thread) => thread.id === threadId,
      ),
    ),
    false,
  );
}

export function assertProjectThreadPresent(
  queryClient: QueryClient,
  projectId: string,
  threadId: string,
  cacheApiUrl = apiUrl,
): void {
  const projectThreadCaches = queryClient.getQueriesData<unknown>({
    queryKey: queryKeys.projectThreadsRoot(cacheApiUrl, projectId),
  });
  assert.ok(projectThreadCaches.length > 0);
  assert.equal(
    projectThreadCaches.some(([, cachedData]) =>
      projectThreadsFromCachedQueryData(cachedData).some(
        (thread) => thread.id === threadId,
      ),
    ),
    true,
  );
}

export function assertProjectThreadAbsentIfCacheExists(
  queryClient: QueryClient,
  projectId: string,
  threadId: string,
  cacheApiUrl = apiUrl,
): void {
  const projectThreadCaches = queryClient.getQueriesData<unknown>({
    queryKey: queryKeys.projectThreadsRoot(cacheApiUrl, projectId),
  });
  assert.equal(
    projectThreadCaches.some(([, cachedData]) =>
      projectThreadsFromCachedQueryData(cachedData).some(
        (thread) => thread.id === threadId,
      ),
    ),
    false,
  );
}

export function renderRuntime({
  captureWorkspaceState,
  currentPdfContext = currentPdfContextValue,
  initialData,
  initialSearchParams,
  onChatThreadNavigation,
  onRuntimeControls,
  onRuntimeLayout,
  onRestoreSubmittedText,
  onRuntimeSnapshot,
  onProjectControls = () => {},
  onRouteControls = () => {},
  onRunRegistry = () => {},
  onUrlUpdate = () => {},
  pdfHighlights = pdfHighlightContextValue,
  queryClient,
}: {
  captureWorkspaceState?: () => ChatThreadWorkspaceStateUpdateForApi | null;
  currentPdfContext?: PdfCurrentContextValue;
  initialData: WorkspaceQueryFixture;
  initialSearchParams: string;
  onChatThreadNavigation?: ThreadNavigationHandler;
  onRuntimeControls: (controls: RuntimeControls) => void;
  onRuntimeLayout?: (threadId: string | null) => void;
  onRestoreSubmittedText?: (text: string) => void;
  onRuntimeSnapshot?: (snapshot: RuntimeSnapshot) => void;
  onProjectControls?: (controls: ProjectControls) => void;
  onRouteControls?: (controls: RouteControls) => void;
  onRunRegistry?: (controls: RunRegistryTestControls) => void;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfHighlights?: PdfViewerHighlightContextValue;
  queryClient: QueryClient;
}) {
  return render(
    createElement(
      ChatRuntimeTestHarness,
      {
        currentPdfContext,
        initialSearchParams,
        onChatThreadNavigation,
        onUrlUpdate,
        pdfHighlights,
        queryClient,
      },
      createElement(
        RuntimeTestFragment,
        null,
        createElement(ChatRunRegistryProbe, { onControls: onRunRegistry }),
        createElement(ProjectProbe, { onControls: onProjectControls }),
        createElement(RouteProbe, { onControls: onRouteControls }),
        createElement(ChatActionsProbe, {
          captureWorkspaceState,
          onControls: onRuntimeControls,
          onLayout: onRuntimeLayout,
          onRestoreSubmittedText,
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
