import "@/test/dom-test-setup";

/* eslint-disable react-refresh/only-export-components -- test support intentionally exports harness helpers beside its mounted fixture components. */

import assert from "node:assert/strict";
import type { TestContext } from "node:test";
import {
  Fragment,
  createElement,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useAuiState } from "@assistant-ui/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type {
  ChatMessageRead,
  ChatStreamRequest,
  ChatThreadCreate,
  DocumentChatAnchorRead,
  PublicChatSelection,
} from "@/lib/api-client/types.gen";
import { createPendingSelection } from "@/lib/chat/scope";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type {
  ChatThread,
  ChatThreadSummary,
  PdfChatMessage,
} from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { useSettingsStore } from "@/lib/settings-store";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { Toaster } from "@/components/ui/sonner";
import {
  ensureCssModuleHooks,
  registerTestModuleStubs,
} from "@/test/module-hooks";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import { MessageList } from "@/sections/chat/messages/message-list";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { PdfViewerSelectionContext } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";
import { useSelection } from "@/providers/selection";
import {
  ChatRuntimeProviderTestBoundary,
  type MathReaderRunContext,
} from "./chat-runtime-provider";
import {
  createChatRuntimeTestController,
  type ChatRuntimeTestController,
} from "./chat-runtime-test-controller";
import {
  useSessionChatRuntimeDestructiveActions,
  type SessionChatRuntimeDestructiveActions,
} from "./session-chat-runtime";

ensureCssModuleHooks();
const TestChatRuntimeProvider =
  ChatRuntimeProviderTestBoundary<ChatRuntimeTestController>;
const { ChatPanel } = await (async () => {
  const hooks = registerTestModuleStubs({ nextImage: true });
  try {
    return await import("@/sections/chat/chat-panel");
  } finally {
    hooks.deregister();
  }
})();

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & { children?: ReactNode };

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

export const apiUrl = "http://api.test";
const now = "2026-07-19T12:00:00.000Z";
export const projectA = "project-a";
export const projectB = "project-b";
export const threadA = canonicalThreadId(
  "11111111-1111-4111-8111-111111111111",
);
export const threadB = canonicalThreadId(
  "22222222-2222-4222-8222-222222222222",
);
export const threadC = canonicalThreadId(
  "33333333-3333-4333-8333-333333333333",
);
export const boundedWait = { interval: 10, timeout: 1_000 } as const;
export const runConfig = {
  custom: {
    mathReader: {
      selections: [],
      settings: {},
      workspaceState: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
      },
    },
  },
} satisfies { custom: { mathReader: MathReaderRunContext } };

export const oldSettings = {
  agentApiKey: "old-key",
  agentBaseUrl: "https://old.example/v1",
  agentModel: "old-model",
  agentProvider: "openai",
  agentReasoningEffort: "low",
} as const;
export const newSettings = {
  agentApiKey: "new-key",
  agentBaseUrl: "https://new.example/v1",
  agentModel: "new-model",
  agentProvider: "anthropic",
  agentReasoningEffort: "high",
} as const;
const historicalSelection = {
  document_id: "document-old",
  document_title: "Historical selection",
  pages: [
    {
      page_index: 2,
      rects: [{ x0: 1, x1: 4, y0: 2, y1: 5 }],
    },
  ],
  text: "Context from the original question",
} satisfies PublicChatSelection;

export function historyMessage(
  threadId: string,
  id: string,
  role: ChatMessageRead["role"],
  content: string,
  selections = false,
): ChatMessageRead {
  return {
    content,
    created_at: now,
    id,
    metadata_json: selections
      ? {
          selections: [
            { ...historicalSelection, pages: [...historicalSelection.pages] },
          ],
        }
      : null,
    role,
    thread_id: threadId,
    updated_at: now,
  };
}

export function threadFixture(id: string, projectId: string): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(id),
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

function threadSummaryFixture(thread: ChatThread): ChatThreadSummary {
  return {
    created_at: thread.created_at,
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
}

const threads = [
  threadFixture(threadA, projectA),
  threadFixture(threadB, projectA),
  threadFixture(threadC, projectB),
];

type ControlledStream = Readonly<{
  abort: () => void;
  finish: () => void;
  pushText: (text: string) => void;
}>;

function createControlledStream(
  streamKey: string,
  messageId: string,
  signal: AbortSignal,
  streams: Map<string, ControlledStream>,
  activeStreams: Set<ControlledStream>,
  onAbort: () => void,
  onFinish: (text: string) => void,
): Readonly<{ response: Response; stream: ControlledStream }> {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined;
  let settled = false;
  let accumulatedText = "";
  const enqueue = (chunk: unknown) => {
    if (settled || !controller) return;
    controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));
  };
  const release = () => {
    signal.removeEventListener("abort", abort);
    activeStreams.delete(controlledStream);
    if (streams.get(streamKey) === controlledStream) streams.delete(streamKey);
  };
  const abort = () => {
    if (settled) return;
    settled = true;
    release();
    onAbort();
    controller?.error(
      new DOMException("The operation was aborted.", "AbortError"),
    );
  };
  const stream = new ReadableStream<Uint8Array>({
    start(nextController) {
      controller = nextController;
      enqueue({
        type: "start",
        messageId,
        messageMetadata: { backend_message_id: messageId },
      });
      enqueue({ type: "text-start", id: "text-1" });
    },
    cancel() {
      if (settled) return;
      settled = true;
      release();
      onAbort();
    },
  });
  const controlledStream: ControlledStream = {
    abort,
    finish: () => {
      if (settled) return;
      enqueue({ type: "text-end", id: "text-1" });
      enqueue({ type: "finish", finishReason: "stop" });
      controller?.enqueue(encoder.encode("data: [DONE]\n\n"));
      settled = true;
      onFinish(accumulatedText);
      release();
      controller?.close();
    },
    pushText: (text) => {
      accumulatedText += text;
      enqueue({ type: "text-delta", id: "text-1", delta: text });
    },
  };
  streams.set(streamKey, controlledStream);
  activeStreams.add(controlledStream);
  if (signal.aborted) abort();
  else signal.addEventListener("abort", abort, { once: true });
  return {
    response: new Response(stream, {
      headers: {
        "content-type": "text/event-stream",
        "x-resumable-stream-id": `stream-${messageId}`,
        "x-vercel-ai-ui-message-stream": "v1",
      },
      status: 200,
    }),
    stream: controlledStream,
  };
}

export function selectedMessageText(
  controller: ChatRuntimeTestController,
): string {
  const selected = controller.observation.getSelectedThread();
  return controller.observation
    .getThread(selected.localThreadId)
    .messages.flatMap(
      (message) =>
        message.content as readonly { type: string; text?: string }[],
    )
    .filter((part) => part.type === "text")
    .map((part) => part.text ?? "")
    .join("|");
}

export type RuntimeSnapshot = Readonly<{
  actions: SessionChatRuntimeDestructiveActions;
  controller: ChatRuntimeTestController;
  deleteThread: ReturnType<typeof useThreadDelete>["deleteThread"];
  localThreadId: string;
  projectId: string;
}>;

type ProbeSnapshot = Omit<RuntimeSnapshot, "controller">;

function Probe({ onSnapshot }: { onSnapshot: (value: ProbeSnapshot) => void }) {
  const actions = useSessionChatRuntimeDestructiveActions();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const {
    activeProjectId,
    apiUrl: scopeApiUrl,
    threadId,
  } = useWorkspaceScope();
  const clearActiveThreadId = useCallback(() => undefined, []);
  const { deleteThread } = useThreadDelete({
    apiUrl: scopeApiUrl,
    clearActiveThreadId,
    projectId: activeProjectId,
    threadId,
  });

  useEffect(() => {
    onSnapshot({
      actions,
      deleteThread,
      localThreadId,
      projectId: activeProjectId,
    });
  }, [actions, activeProjectId, deleteThread, localThreadId, onSnapshot]);
  return null;
}

function ProjectKeyedProbe({
  onSnapshot,
}: {
  onSnapshot: (value: ProbeSnapshot) => void;
}) {
  const { activeProjectId, apiUrl: scopeApiUrl } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope apiUrl={scopeApiUrl} projectId={activeProjectId}>
      <Probe onSnapshot={onSnapshot} />
    </WorkspaceSelectionScope>
  );
}

function SelectedProjectThreadQueryObserver() {
  const { activeProjectId, apiUrl: scopeApiUrl } = useWorkspaceScope();
  useProjectThreadsInfinite(
    scopeApiUrl,
    activeProjectId,
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  );
  return null;
}

function WorkspaceCaptureRegistration({
  onCapture,
}: {
  onCapture: (projectId: string) => MathReaderRunContext["workspaceState"];
}) {
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  const {
    activeProjectId: projectId,
    apiUrl: scopeApiUrl,
    threadId,
  } = useWorkspaceScope();
  const capture = useCallback(() => {
    return {
      payload: onCapture(projectId),
      scope: {
        apiUrl: scopeApiUrl,
        projectId,
        threadId: threadId ?? null,
      },
    };
  }, [onCapture, projectId, scopeApiUrl, threadId]);

  useLayoutEffect(() => {
    captureWorkspaceRef.current = capture;
    return () => {
      if (captureWorkspaceRef.current === capture) {
        captureWorkspaceRef.current = null;
      }
    };
  }, [capture, captureWorkspaceRef]);
  return null;
}

const emptyPdfViewerHighlights = {
  clearTransientHighlightOwner: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
};

function ChatPanelSelectionFixture({
  onControls,
  pendingSelectionText,
}: {
  onControls: (controls: SelectionFixtureControls | null) => void;
  pendingSelectionText?: string;
}) {
  const {
    completePendingSelectionWithRawFallback,
    removeCapturedPendingSelections,
    reservePendingSelection,
  } = useSelection();

  const addPendingSelection = useCallback(
    (text: string, ready = true) => {
      const admitted = reservePendingSelection({
        backendDocumentId: "fixture-backend-document",
        highlightRegions: [],
        rawSelection: createPendingSelection({
          document_title: "fixture.pdf",
          identity: {
            type: "viewer",
            viewerDocumentId: "fixture-viewer-document",
          },
          pages: [
            {
              page_index: 0,
              rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }],
            },
          ],
          text,
        }),
      });
      assert.equal(admitted.ok, true);
      if (!admitted.ok) throw new Error("Expected pending selection admission");
      if (ready) {
        assert.equal(
          completePendingSelectionWithRawFallback(admitted.entry.id),
          true,
        );
      }
      return admitted.entry.id;
    },
    [completePendingSelectionWithRawFallback, reservePendingSelection],
  );

  const controls = useMemo<SelectionFixtureControls>(
    () => ({
      addPendingSelection,
      completePendingSelection: (id: string) => {
        assert.equal(completePendingSelectionWithRawFallback(id), true);
      },
    }),
    [addPendingSelection, completePendingSelectionWithRawFallback],
  );

  useLayoutEffect(() => {
    onControls(controls);
    return () => onControls(null);
  }, [controls, onControls]);

  useLayoutEffect(() => {
    if (!pendingSelectionText) return;
    addPendingSelection(pendingSelectionText);
  }, [addPendingSelection, pendingSelectionText]);

  return (
    <PdfViewerSelectionContext.Provider
      value={{
        addDraftToContext: () => null,
        removePendingEntries: (entries) => {
          removeCapturedPendingSelections(entries.map(({ id }) => id));
        },
        viewerSelectionDraft: null,
      }}
    >
      <ChatPanel />
    </PdfViewerSelectionContext.Provider>
  );
}

function ProjectKeyedChatPanel({
  onCapture,
  onSelectionControls,
  pendingSelectionText,
}: {
  onCapture: (projectId: string) => MathReaderRunContext["workspaceState"];
  onSelectionControls: (controls: SelectionFixtureControls | null) => void;
  pendingSelectionText?: string;
}) {
  const { activeProjectId, apiUrl: scopeApiUrl } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope apiUrl={scopeApiUrl} projectId={activeProjectId}>
      <PdfViewerHighlightContext.Provider value={emptyPdfViewerHighlights}>
        <WorkspaceCaptureRegistration onCapture={onCapture} />
        <ChatPanelSelectionFixture
          onControls={onSelectionControls}
          pendingSelectionText={pendingSelectionText}
        />
      </PdfViewerHighlightContext.Provider>
    </WorkspaceSelectionScope>
  );
}

type SelectionFixtureControls = Readonly<{
  addPendingSelection: (text: string, ready?: boolean) => string;
  completePendingSelection: (id: string) => void;
}>;

function ProjectNavigation() {
  return (
    <ProjectActionsProvider>
      <NavigationSidebar onCollapse={() => undefined} />
    </ProjectActionsProvider>
  );
}

export type RuntimeHarness = Readonly<{
  addPendingSelection: (text: string, ready?: boolean) => string;
  aborted: Set<string>;
  completePendingSelection: (id: string) => void;
  container: HTMLElement;
  forkRequests: string[];
  getCachedThread: (threadId: string) => ChatThread | undefined;
  getCachedMessages: (threadId: string) => PdfChatMessage[] | undefined;
  getCachedDocumentAnchors: (
    documentId: string,
  ) => DocumentChatAnchorRead[] | undefined;
  events: string[];
  invalidatedQueryKeys: readonly unknown[][];
  messageRequests: Array<
    Readonly<{ fromMessageId: string | null; threadId: string }>
  >;
  pendingQueryCount: () => number;
  postThreadIds: string[];
  resumeRequests: Array<Readonly<{ streamId: string; threadId: string }>>;
  resumeSnapshots: Array<
    Readonly<{
      messages: Array<Readonly<{ id: string; role: string }>>;
      streamId: string;
      threadId: string;
    }>
  >;
  streamRequests: Array<
    Readonly<{ bodyThreadId: unknown; pathThreadId: string }>
  >;
  createRequests: Array<
    Readonly<{
      body: ChatThreadCreate;
      idempotencyKey: string;
      projectId: string;
      threadId: string;
    }>
  >;
  renameRequests: Array<Readonly<{ threadId: string; title: string }>>;
  navigationAttempts: string[];
  rejectNavigation: () => void;
  replaceWorkspaceCapture: () => void;
  releaseInitialization: () => void;
  releaseMessages: () => void;
  releaseStreamResponse: () => void;
  resolveNavigation: () => void;
  routeUpdates: URLSearchParams[];
  runtimeIdentities: object[];
  selectRoute: (projectId: string, threadId?: string) => void;
  snapshot: () => RuntimeSnapshot;
  stream: (threadId: string) => ControlledStream;
  streamBodies: ChatStreamRequest[];
  streams: Map<string, ControlledStream>;
  stopRequests: Array<Readonly<{ threadId: string }>>;
  workspaceCaptureCount: () => number;
}>;

export function renderRuntimeHarness(
  t: TestContext,
  options: Readonly<{
    assistantMessageIds?: readonly string[];
    delayInitialization?: boolean;
    delayMessages?: boolean;
    delayStreamResponse?: boolean;
    failInitialization?: boolean;
    forkResponseStatus?: number;
    gateNavigation?: boolean;
    initialProjectId: string;
    initialThreadId?: string;
    initialMessages?: ChatMessageRead[];
    initialDocumentAnchors?: readonly Readonly<{
      anchors: DocumentChatAnchorRead[];
      documentId: string;
    }>[];
    messagesResponse?: Readonly<{
      body?: BodyInit | null;
      headers?: HeadersInit;
      status: number;
    }>;
    messagesForRequest?: (
      request: Readonly<{
        fromMessageId: string | null;
        threadId: string;
      }>,
    ) => ChatMessageRead[] | Promise<ChatMessageRead[]>;
    onResumeRequest?: (threadId: string, streamId: string) => void;
    observeSelectedProjectThreads?: boolean;
    pendingSelectionText?: string;
    projectThreads?: readonly ChatThread[];
    projectThreadRefetchFailuresAfterDelete?: number;
    renderChatPanel?: boolean;
    renderMessages?: boolean;
    renderProjectNavigation?: boolean;
    renderToaster?: boolean;
    resumeResponse?: Readonly<{
      body?: BodyInit | null;
      headers?: HeadersInit;
      simulateNetworkEmptyBody?: boolean;
      status: number;
    }>;
    stopResponse?: Readonly<{
      body?: BodyInit | null;
      headers?: HeadersInit;
      status: number;
    }>;
    streamError?: Readonly<{
      code: string;
      details: Record<string, unknown>;
      message: string;
    }>;
    workspaceStateForCapture?: (
      captureNumber: number,
      projectId: string,
    ) => MathReaderRunContext["workspaceState"];
    workspaceStateForRegistration?: (
      registrationNumber: number,
      captureNumber: number,
      projectId: string,
    ) => MathReaderRunContext["workspaceState"];
  }>,
): RuntimeHarness {
  const streams = new Map<string, ControlledStream>();
  const activeStreams = new Set<ControlledStream>();
  const aborted = new Set<string>();
  const deletedThreads = new Set<string>();
  const availableThreads = options.projectThreads ?? threads;
  const ensuredThreads: ChatThread[] = [];
  const events: string[] = [];
  const forkRequests: string[] = [];
  const invalidatedQueryKeys: unknown[][] = [];
  const navigationAttempts: string[] = [];
  const postThreadIds: string[] = [];
  const resumeRequests: Array<
    Readonly<{ streamId: string; threadId: string }>
  > = [];
  const resumeSnapshots: Array<
    Readonly<{
      messages: Array<Readonly<{ id: string; role: string }>>;
      streamId: string;
      threadId: string;
    }>
  > = [];
  const stopRequests: Array<Readonly<{ threadId: string }>> = [];
  const streamRequests: Array<
    Readonly<{ bodyThreadId: unknown; pathThreadId: string }>
  > = [];
  const streamBodies: ChatStreamRequest[] = [];
  const messageRequests: Array<
    Readonly<{ fromMessageId: string | null; threadId: string }>
  > = [];
  const completedTailByThread = new Map<
    string,
    Map<string, readonly [ChatMessageRead, ChatMessageRead]>
  >();
  const createRequests: Array<
    Readonly<{
      body: ChatThreadCreate;
      idempotencyKey: string;
      projectId: string;
      threadId: string;
    }>
  > = [];
  const routeUpdates: URLSearchParams[] = [];
  const renameRequests: Array<Readonly<{ threadId: string; title: string }>> =
    [];
  const runtimeIdentities: object[] = [];
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  const invalidateQueries = queryClient.invalidateQueries.bind(queryClient);
  queryClient.invalidateQueries = ((filters, options) => {
    if (filters?.queryKey) {
      invalidatedQueryKeys.push([...filters.queryKey]);
    }
    return invalidateQueries(filters, options);
  }) as typeof queryClient.invalidateQueries;
  for (const fixture of options.initialDocumentAnchors ?? []) {
    queryClient.setQueryData(
      queryKeys.documentChatAnchors(apiUrl, fixture.documentId),
      fixture.anchors,
    );
  }
  let latest: RuntimeSnapshot | undefined;
  let testController: ChatRuntimeTestController | null = null;
  let selectRoute: ((projectId: string, threadId?: string) => void) | undefined;
  let replaceWorkspaceCapture: (() => void) | undefined;
  let selectionControls: SelectionFixtureControls | null = null;
  let cleanupStarted = false;
  let rejectPendingNavigation: (() => void) | undefined;
  let resolvePendingNavigation: (() => void) | undefined;
  const workspaceStateForCapture = options.workspaceStateForCapture;
  const workspaceStateForRegistration = options.workspaceStateForRegistration;
  let initializationSettled = !options.delayInitialization;
  let initializationFailuresRemaining = options.failInitialization ? 1 : 0;
  let projectThreadRefetchFailuresAfterDelete =
    options.projectThreadRefetchFailuresAfterDelete ?? 0;
  let resolveInitializationGate: (() => void) | undefined;
  let resolveMessagesGate: (() => void) | undefined;
  let resolveStreamResponseGate: (() => void) | undefined;
  let workspaceCaptureCount = 0;
  let createdThreadSequence = 1;
  const createdThreadByIdempotencyKey = new Map<string, ChatThread>();
  const initializationGate = options.delayInitialization
    ? new Promise<void>((resolve) => {
        resolveInitializationGate = resolve;
      })
    : Promise.resolve();
  const releaseInitialization = () => {
    if (initializationSettled) return;
    initializationSettled = true;
    resolveInitializationGate?.();
  };
  const messagesGate = options.delayMessages
    ? new Promise<void>((resolve) => {
        resolveMessagesGate = resolve;
      })
    : Promise.resolve();
  const releaseMessages = () => {
    resolveMessagesGate?.();
    resolveMessagesGate = undefined;
  };
  const streamResponseGate = options.delayStreamResponse
    ? new Promise<void>((resolve) => {
        resolveStreamResponseGate = resolve;
      })
    : Promise.resolve();
  const releaseStreamResponse = () => {
    resolveStreamResponseGate?.();
    resolveStreamResponseGate = undefined;
  };
  const onChatThreadNavigation = (
    nextThreadId: string,
    commit: () => Promise<void>,
  ) => {
    navigationAttempts.push(nextThreadId);
    events.push(`navigate:${nextThreadId}`);
    if (!options.gateNavigation) return commit();
    return new Promise<void>((resolve, reject) => {
      resolvePendingNavigation = () => {
        resolvePendingNavigation = undefined;
        rejectPendingNavigation = undefined;
        resolve();
      };
      rejectPendingNavigation = () => {
        resolvePendingNavigation = undefined;
        rejectPendingNavigation = undefined;
        reject(new Error("Navigation rejected by the test harness."));
      };
    });
  };
  const initialSearchParams = new URLSearchParams({
    apiUrl,
    projectId: options.initialProjectId,
    ...(options.initialThreadId ? { threadId: options.initialThreadId } : {}),
  });
  const previousWorkspaceState = useWorkspaceStateStore.getState();
  const originalFetch = globalThis.fetch;
  const originalMatchMedia = window.matchMedia;
  if (options.renderToaster && typeof originalMatchMedia !== "function") {
    window.matchMedia = (query: string) =>
      ({
        addEventListener: () => undefined,
        addListener: () => undefined,
        dispatchEvent: () => false,
        matches: false,
        media: query,
        onchange: null,
        removeEventListener: () => undefined,
        removeListener: () => undefined,
      }) satisfies MediaQueryList;
  }
  const handleSnapshot = (snapshot: ProbeSnapshot) => {
    assert.ok(testController);
    latest = { ...snapshot, controller: testController };
    runtimeIdentities.push(testController.observation.sessionIdentity);
  };
  const handleTestController = (
    controller: ChatRuntimeTestController | null,
  ) => {
    testController = controller;
    if (controller && latest) {
      latest = { ...latest, controller };
      runtimeIdentities.push(controller.observation.sessionIdentity);
    }
  };
  const handleSelectionControls = (
    controls: SelectionFixtureControls | null,
  ) => {
    selectionControls = controls;
  };
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const projectThreadMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads\/([^/]+)$/,
    );
    const projectThreadsMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
    );
    const streamMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/stream$/,
    );
    const retainedStreamMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/streams\/([^/]+)$/,
    );
    const activeStreamMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/active-stream$/,
    );
    const threadMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)$/,
    );
    const forkMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/messages\/([^/]+)\/fork$/,
    );
    const knownThread = [...ensuredThreads, ...availableThreads].find(
      (candidate) => url.pathname.includes(candidate.id),
    );

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json([
        { id: projectA, name: "Project A" },
        { id: projectB, name: "Project B" },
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
      if (
        deletedThreads.size > 0 &&
        projectThreadRefetchFailuresAfterDelete > 0
      ) {
        projectThreadRefetchFailuresAfterDelete -= 1;
        return Response.json(
          {
            error: {
              code: "thread_directory_refetch_failed",
              message: "Synthetic project-thread refetch failure.",
            },
          },
          { status: 500 },
        );
      }
      const targetProjectId = url.pathname.split("/")[4];
      const matchingThreads = [...ensuredThreads, ...availableThreads].filter(
        (candidate) =>
          candidate.project_id === targetProjectId &&
          !deletedThreads.has(candidate.id),
      );
      const offset = Number(url.searchParams.get("offset") ?? "0");
      const limit = Number(
        url.searchParams.get("limit") ?? String(matchingThreads.length),
      );
      return Response.json(
        matchingThreads.slice(offset, offset + limit).map(threadSummaryFixture),
      );
    }
    if (request.method === "POST" && projectThreadsMatch) {
      const capturedProjectId = projectThreadsMatch[1];
      const idempotencyKey = request.headers.get("Idempotency-Key");
      assert.ok(idempotencyKey);
      const body: unknown = await request.clone().json();
      assert.ok(body && typeof body === "object");
      assert.ok("title" in body && typeof body.title === "string");
      assert.ok("workspaceState" in body && body.workspaceState !== null);
      let createdThread = createdThreadByIdempotencyKey.get(idempotencyKey);
      if (!createdThread) {
        const serverThreadId = `99999999-9999-4999-8999-${String(
          createdThreadSequence++,
        ).padStart(12, "0")}`;
        createdThread = threadFixture(serverThreadId, capturedProjectId);
        createdThreadByIdempotencyKey.set(idempotencyKey, createdThread);
        ensuredThreads.unshift(createdThread);
      }
      createRequests.push({
        body: body as ChatThreadCreate,
        idempotencyKey,
        projectId: capturedProjectId,
        threadId: createdThread.id,
      });
      await initializationGate;
      if (cleanupStarted) {
        throw new DOMException("The test was cleaned up.", "AbortError");
      }
      events.push(`create:${createdThread.id}`);
      if (initializationFailuresRemaining > 0) {
        initializationFailuresRemaining -= 1;
        return Response.json(
          {
            error: {
              code: "initialization_failed",
              message: "Unable to initialize this chat.",
            },
          },
          { status: 500 },
        );
      }
      return Response.json(createdThread);
    }
    if (request.method === "DELETE" && projectThreadMatch) {
      const threadId = projectThreadMatch[2];
      events.push(`delete:${threadId}`);
      deletedThreads.add(threadId);
      return new Response(null, { status: 204 });
    }
    if (request.method === "PATCH" && threadMatch) {
      const threadId = threadMatch[1];
      const body: unknown = await request.clone().json();
      assert.ok(body && typeof body === "object");
      assert.ok("title" in body && typeof body.title === "string");
      renameRequests.push({ threadId, title: body.title });
      const thread = [...ensuredThreads, ...availableThreads].find(
        (candidate) => candidate.id === threadId,
      );
      assert.ok(thread);
      return Response.json({ ...thread, title: body.title });
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      const threadId = url.pathname.split("/")[5];
      const fromMessageId = url.searchParams.get("from_message_id");
      events.push(`messages:${threadId}`);
      const messageRequest = { fromMessageId, threadId };
      messageRequests.push(messageRequest);
      await messagesGate;
      if (options.messagesForRequest) {
        return Response.json(await options.messagesForRequest(messageRequest));
      }
      if (options.messagesResponse) {
        return new Response(options.messagesResponse.body ?? null, {
          headers: options.messagesResponse.headers,
          status: options.messagesResponse.status,
        });
      }
      if (fromMessageId) {
        const tail = completedTailByThread.get(threadId)?.get(fromMessageId);
        if (!tail) {
          return Response.json(
            {
              error: {
                code: "missing_completed_tail",
                message: `No completed tail exists at ${fromMessageId}.`,
              },
            },
            { status: 500 },
          );
        }
        return Response.json(tail);
      }
      return Response.json(options.initialMessages ?? []);
    }
    if (request.method === "GET" && retainedStreamMatch) {
      const [, threadId, streamId] = retainedStreamMatch;
      resumeRequests.push({ streamId, threadId });
      const messages = (() => {
        try {
          return (
            latest?.controller.observation.getThread(threadId).messages ?? []
          ).map((message) => ({ id: message.id, role: message.role }));
        } catch {
          return [];
        }
      })();
      resumeSnapshots.push({ messages, streamId, threadId });
      events.push(`resume:${threadId}:${streamId}`);
      options.onResumeRequest?.(threadId, streamId);
      const configured = options.resumeResponse ?? { status: 204 };
      const response = new Response(configured.body ?? null, {
        headers:
          configured.headers ??
          (configured.status === 200
            ? {
                "content-type": "text/event-stream",
                "x-vercel-ai-ui-message-stream": "v1",
              }
            : undefined),
        status: configured.status,
      });
      if (configured.simulateNetworkEmptyBody) {
        Object.defineProperty(response, "body", {
          configurable: true,
          value: new ReadableStream<Uint8Array>({
            start(controller) {
              controller.close();
            },
          }),
        });
      }
      return response;
    }
    if (request.method === "DELETE" && activeStreamMatch) {
      const [, threadId] = activeStreamMatch;
      stopRequests.push({ threadId });
      events.push(`stop:${threadId}`);
      const configured = options.stopResponse ?? { status: 204 };
      return new Response(configured.body ?? null, {
        headers: configured.headers,
        status: configured.status,
      });
    }
    if (request.method === "POST" && forkMatch) {
      const [, sourceThreadId] = forkMatch;
      forkRequests.push(sourceThreadId);
      if (options.forkResponseStatus && options.forkResponseStatus >= 400) {
        return Response.json(
          {
            error: {
              code: "fork_failed",
              message: "Synthetic fork failure.",
            },
          },
          { status: options.forkResponseStatus },
        );
      }
      return Response.json(threadFixture(threadC, projectA));
    }
    if (request.method === "GET" && knownThread) {
      return Response.json(knownThread);
    }
    if (
      request.method === "GET" &&
      /^\/api\/v1\/chat\/threads\/[^/]+$/.test(url.pathname)
    ) {
      const remoteId = url.pathname.split("/").at(-1)!;
      const initialized = createRequests.find(
        (request) => request.threadId === remoteId,
      );
      if (initialized) {
        return Response.json(threadFixture(remoteId, initialized.projectId));
      }
    }
    if (request.method === "POST" && streamMatch) {
      const threadId = streamMatch[1];
      const body = (
        typeof init?.body === "string"
          ? JSON.parse(init.body)
          : await request.clone().json()
      ) as { id?: unknown };
      postThreadIds.push(threadId);
      streamRequests.push({
        bodyThreadId: body.id,
        pathThreadId: threadId,
      });
      const streamBody = body as ChatStreamRequest;
      streamBodies.push(streamBody);
      events.push(`post:${threadId}`);
      await streamResponseGate;
      if (options.streamError) {
        return Response.json(
          {
            error: {
              ...options.streamError,
              request_id: "private-request-id",
            },
          },
          { status: 409 },
        );
      }
      const assistantMessageId =
        options.assistantMessageIds?.[streamBodies.length - 1] ?? threadId;
      const cursorMessageId = (() => {
        if (streamBody.trigger === "submit-message") {
          return streamBody.message.id;
        }
        const completedTail = [
          ...(completedTailByThread.get(threadId)?.values() ?? []),
        ].find(([, assistant]) => assistant.id === streamBody.messageId);
        if (completedTail) return completedTail[0].id;
        const targetIndex = (options.initialMessages ?? []).findIndex(
          (message) => message.id === streamBody.messageId,
        );
        return targetIndex > 0 &&
          options.initialMessages?.[targetIndex - 1]?.role === "human"
          ? options.initialMessages[targetIndex - 1]!.id
          : streamBody.messageId;
      })();
      const humanMessage = (() => {
        if (streamBody.trigger === "submit-message") {
          return historyMessage(
            threadId,
            cursorMessageId,
            "human",
            streamBody.message.parts
              .filter((part) => part.type === "text")
              .map((part) => part.text)
              .join(""),
          );
        }
        return (
          [...(completedTailByThread.get(threadId)?.values() ?? [])].find(
            ([human]) => human.id === cursorMessageId,
          )?.[0] ??
          options.initialMessages?.find(
            (message) =>
              message.id === cursorMessageId && message.role === "human",
          ) ??
          historyMessage(threadId, cursorMessageId, "human", "")
        );
      })();
      const controlled = createControlledStream(
        threadId,
        assistantMessageId,
        request.signal,
        streams,
        activeStreams,
        () => {
          aborted.add(threadId);
          events.push(`abort:${threadId}`);
        },
        (assistantText) => {
          let tails = completedTailByThread.get(threadId);
          if (!tails) {
            tails = new Map();
            completedTailByThread.set(threadId, tails);
          }
          tails.set(cursorMessageId, [
            humanMessage,
            historyMessage(threadId, assistantMessageId, "ai", assistantText),
          ]);
        },
      );
      if (cleanupStarted) controlled.stream.abort();
      return controlled.response;
    }
    return new Response(`Unexpected ${request.method} ${url.pathname}`, {
      status: 500,
    });
  };

  function TestTree() {
    const [searchParams, setSearchParams] = useState(initialSearchParams);
    const [workspaceRegistration, setWorkspaceRegistration] = useState(0);
    const handleWorkspaceCapture = useCallback(
      (projectId: string) => {
        workspaceCaptureCount += 1;
        return (
          workspaceStateForRegistration?.(
            workspaceRegistration,
            workspaceCaptureCount,
            projectId,
          ) ??
          workspaceStateForCapture?.(workspaceCaptureCount, projectId) ?? {
            activeDocumentId: null,
            openDocumentIds: [],
            pageByDocumentId: {},
          }
        );
      },
      [workspaceRegistration],
    );
    useEffect(() => {
      selectRoute = (nextProjectId, nextThreadId) => {
        setSearchParams(
          new URLSearchParams({
            apiUrl,
            projectId: nextProjectId,
            ...(nextThreadId ? { threadId: nextThreadId } : {}),
          }),
        );
      };
      return () => {
        selectRoute = undefined;
      };
    }, []);
    useEffect(() => {
      replaceWorkspaceCapture = () => {
        setWorkspaceRegistration((current) => current + 1);
      };
      return () => {
        replaceWorkspaceCapture = undefined;
      };
    }, []);
    const onUrlUpdate = useCallback((event: UrlUpdateEvent) => {
      const nextSearchParams = new URLSearchParams(event.searchParams);
      routeUpdates.push(nextSearchParams);
      setSearchParams(nextSearchParams);
    }, []);

    return createElement(
      OptionalChildrenNuqsTestingAdapter,
      { hasMemory: true, onUrlUpdate, searchParams },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: searchParams },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(
              WorkspaceNavigationProvider,
              { onChatThreadNavigation },
              createElement(
                TestChatRuntimeProvider,
                {
                  createController: createChatRuntimeTestController,
                  onController: handleTestController,
                },
                createElement(
                  Fragment,
                  null,
                  options.renderToaster ? createElement(Toaster) : null,
                  createElement(ProjectKeyedProbe, {
                    onSnapshot: handleSnapshot,
                  }),
                  options.observeSelectedProjectThreads
                    ? createElement(SelectedProjectThreadQueryObserver)
                    : null,
                  options.renderProjectNavigation
                    ? createElement(ProjectNavigation)
                    : null,
                  options.renderChatPanel
                    ? createElement(ProjectKeyedChatPanel, {
                        onCapture: handleWorkspaceCapture,
                        onSelectionControls: handleSelectionControls,
                        pendingSelectionText: options.pendingSelectionText,
                      })
                    : null,
                  options.renderMessages
                    ? createElement(MessageList, {
                        assistantRendering: {
                          apiUrl,
                          hideToolCalls: false,
                          showReasoning: true,
                        },
                        chatStarted: true,
                        createEditRunContext: () => runConfig.custom.mathReader,
                        footer: null,
                        onFork: () => undefined,
                        projectDocuments: [],
                      })
                    : null,
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  t.after(async () => {
    if (cleanupStarted) return;
    cleanupStarted = true;
    const cancelKnownRuns = () => {
      const controller = latest?.controller;
      if (!controller) return;
      const state = controller.observation.getThreadList();
      const threadIds = new Set([
        state.mainThreadId,
        state.newThreadId,
        ...state.threadIds,
        ...state.archivedThreadIds,
      ]);
      for (const threadId of threadIds) {
        if (!threadId) continue;
        try {
          controller.actions.cancelThread(threadId);
        } catch {
          // A concurrent delete may remove a runtime between the state read and cancel.
        }
      }
    };
    const abortControlledStreams = () => {
      for (const stream of [...activeStreams]) stream.abort();
    };
    try {
      await act(async () => {
        releaseInitialization();
        releaseMessages();
        releaseStreamResponse();
        resolvePendingNavigation?.();
        abortControlledStreams();
        cancelKnownRuns();
        abortControlledStreams();
        view.unmount();
        await Promise.resolve();
      });
    } finally {
      useWorkspaceStateStore.setState({
        activeProjectId: previousWorkspaceState.activeProjectId,
        projects: previousWorkspaceState.projects,
      });
      useSettingsStore.getState().reset();
      queryClient.clear();
      activeStreams.clear();
      streams.clear();
      deletedThreads.clear();
      ensuredThreads.length = 0;
      globalThis.fetch = originalFetch;
      window.matchMedia = originalMatchMedia;
      try {
        for (
          let index = window.sessionStorage.length - 1;
          index >= 0;
          index -= 1
        ) {
          const key = window.sessionStorage.key(index);
          if (key?.startsWith("math-reader:chat-stream:")) {
            window.sessionStorage.removeItem(key);
          }
        }
      } catch {
        // A blocked sessionStorage is already isolated from later harnesses.
      }
    }
  });
  const view = render(createElement(TestTree));

  return {
    addPendingSelection: (text, ready) => {
      assert.ok(selectionControls);
      return selectionControls.addPendingSelection(text, ready);
    },
    aborted,
    completePendingSelection: (id) => {
      assert.ok(selectionControls);
      selectionControls.completePendingSelection(id);
    },
    container: view.container,
    events,
    forkRequests,
    getCachedThread: (threadId) =>
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, canonicalThreadId(threadId)),
      ),
    getCachedDocumentAnchors: (documentId) =>
      queryClient.getQueryData<DocumentChatAnchorRead[]>(
        queryKeys.documentChatAnchors(apiUrl, documentId),
      ),
    getCachedMessages: (threadId) =>
      queryClient.getQueryData<PdfChatMessage[]>(
        queryKeys.threadMessages(apiUrl, canonicalThreadId(threadId)),
      ),
    invalidatedQueryKeys,
    messageRequests,
    pendingQueryCount: () => queryClient.isFetching(),
    navigationAttempts,
    postThreadIds,
    resumeRequests,
    resumeSnapshots,
    streamRequests,
    createRequests,
    renameRequests,
    rejectNavigation: () => {
      assert.ok(rejectPendingNavigation);
      const rejectNavigation = rejectPendingNavigation;
      rejectNavigation();
    },
    replaceWorkspaceCapture: () => {
      assert.ok(replaceWorkspaceCapture);
      replaceWorkspaceCapture();
    },
    releaseInitialization,
    releaseMessages,
    releaseStreamResponse,
    resolveNavigation: () => {
      assert.ok(resolvePendingNavigation);
      resolvePendingNavigation();
    },
    routeUpdates,
    runtimeIdentities,
    selectRoute: (projectId, threadId) => {
      assert.ok(selectRoute);
      selectRoute(projectId, threadId);
    },
    snapshot: () => {
      assert.ok(latest);
      return latest;
    },
    stream: (threadId) => {
      const stream = streams.get(threadId);
      assert.ok(stream, `Expected a controlled stream for ${threadId}`);
      return stream;
    },
    streamBodies,
    streams,
    stopRequests,
    workspaceCaptureCount: () => workspaceCaptureCount,
  };
}

export async function waitForRemoteThread(
  harness: RuntimeHarness,
  threadId: string,
): Promise<RuntimeSnapshot> {
  await waitFor(() => {
    assert.equal(
      harness.snapshot().controller.observation.getSelectedThread()
        .remoteThreadId,
      threadId,
    );
  }, boundedWait);
  return harness.snapshot();
}

export async function waitForStream(
  harness: RuntimeHarness,
  threadId: string,
): Promise<void> {
  await waitFor(() => assert.ok(harness.streams.has(threadId)), boundedWait);
}

export async function waitForRunning(
  controller: ChatRuntimeTestController,
  threadIds: readonly string[],
): Promise<void> {
  await waitFor(() => {
    for (const threadId of threadIds) {
      assert.equal(controller.observation.getThread(threadId).isRunning, true);
    }
  }, boundedWait);
}

export async function waitForStopped(
  controller: ChatRuntimeTestController,
  threadIds: readonly string[],
): Promise<void> {
  await waitFor(() => {
    for (const threadId of threadIds) {
      assert.equal(controller.observation.getThread(threadId).isRunning, false);
    }
  }, boundedWait);
}

export async function appendRun(
  controller: ChatRuntimeTestController,
  prompt: string,
): Promise<void> {
  await act(async () => {
    controller.actions.appendRunToSelected(prompt, runConfig.custom.mathReader);
  });
}

export async function selectHarnessRoute(
  harness: RuntimeHarness,
  projectId: string,
  threadId?: string,
): Promise<void> {
  await act(async () => {
    harness.selectRoute(projectId, threadId);
  });
}

export function assertRequestSettings(
  request: ChatStreamRequest,
  settings: typeof newSettings | typeof oldSettings,
) {
  assert.deepEqual(
    {
      agentApiKey: request.agentApiKey,
      agentBaseUrl: request.agentBaseUrl,
      agentModel: request.agentModel,
      agentProvider: request.agentProvider,
      agentReasoningEffort: request.agentReasoningEffort,
    },
    settings,
  );
}

export async function applyAgentSettings(settings: typeof newSettings) {
  await act(async () => {
    useSettingsStore.getState().setAgentSettings(settings);
  });
}
