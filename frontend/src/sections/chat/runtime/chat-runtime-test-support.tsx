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
  ChatStreamRequest,
  ChatThreadCreate,
} from "@/lib/api-client/types.gen";
import type { ChatAnchorOverlayRead } from "@/lib/api/backend";
import { createPendingSelection } from "@/lib/chat/scope";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread, PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import {
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  type CanonicalChatHistory,
} from "@/lib/chat/threads/history-cache";
import { useSettingsStore } from "@/lib/settings-store";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  ChatThreadCreateMockValidationError,
  chatThreadCreationOperationKey,
  normalizeChatThreadCreate,
  normalizedChatThreadCreateFingerprint,
} from "@/test/chat-thread-creation-mock";
import { Toaster } from "@/components/ui/sonner";
import {
  ensureCssModuleHooks,
  registerTestModuleStubs,
} from "@/test/module-hooks";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import { MessageList } from "@/sections/chat/messages/message-list";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import {
  useRegisterWorkspaceCapture,
  type WorkspaceCaptureReadiness,
} from "@/sections/chat/run/chat-surface-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  PdfViewerSelectionContext,
  type ActiveThreadSelectionHandoff,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useActiveThreadSelectionHandoffRuntime } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-runtime";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";
import { useSelection } from "@/providers/selection";
import type { PendingSelectionEntry } from "@/providers/selection";
import {
  ChatRuntimeProviderTestBoundary,
  type MathReaderRunContext,
  useMathReaderChatRuntime,
} from "./chat-runtime-provider";
import {
  createControlledStream,
  type ControlledStream,
} from "./chat-runtime-controlled-stream-test-support";
import {
  apiUrl,
  boundedWait,
  defaultThreads,
  historyMessage,
  type ChatHistoryFixtureMessage,
  newSettings,
  oldSettings,
  projectA,
  projectB,
  runConfig,
  threadC,
  threadFixture,
  threadSummaryFixture,
} from "./chat-runtime-http-test-support";

export {
  apiUrl,
  boundedWait,
  historyMessage,
  newSettings,
  oldSettings,
  projectA,
  projectB,
  runConfig,
  threadA,
  threadB,
  threadC,
  threadFixture,
} from "./chat-runtime-http-test-support";
import {
  createChatRuntimeTestController,
  type ChatRuntimeTestController,
} from "./chat-runtime-test-controller";
import {
  useSessionCleanup,
  type SessionCleanupActions,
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
  actions: SessionCleanupActions;
  controller: ChatRuntimeTestController;
  deleteThread: ReturnType<typeof useThreadDelete>["deleteThread"];
  localThreadId: string;
  projectId: string;
}>;

type ProbeSnapshot = Omit<RuntimeSnapshot, "controller">;

function Probe({ onSnapshot }: { onSnapshot: (value: ProbeSnapshot) => void }) {
  const actions = useSessionCleanup();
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
  readiness,
  scopeOverride,
}: {
  onCapture: (projectId: string) => MathReaderRunContext["workspaceState"];
  readiness: WorkspaceCaptureReadiness;
  scopeOverride?: Readonly<{
    apiUrl: string;
    projectId: string;
    threadId: string | null;
  }>;
}) {
  const registerWorkspaceCapture = useRegisterWorkspaceCapture();
  const {
    activeProjectId: projectId,
    apiUrl: scopeApiUrl,
    threadId,
  } = useWorkspaceScope();
  const capture = useCallback(() => {
    return {
      payload: onCapture(projectId),
      scope: scopeOverride ?? {
        apiUrl: scopeApiUrl,
        projectId,
        threadId: threadId ?? null,
      },
    };
  }, [onCapture, projectId, scopeApiUrl, scopeOverride, threadId]);

  useLayoutEffect(() => {
    return registerWorkspaceCapture({
      captureWorkspace: readiness === "ready" ? capture : null,
      readiness,
    });
  }, [capture, readiness, registerWorkspaceCapture]);
  return null;
}

const emptyPdfViewerHighlights = {
  clearTransientHighlightOwner: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
};

function ChatPanelSelectionFixture({
  events,
  onActiveThreadSelectionHandoff,
  onControls,
  onPendingSelections,
  pendingSelectionText,
}: {
  events: string[];
  onActiveThreadSelectionHandoff: (
    handoff: ActiveThreadSelectionHandoff | null,
  ) => void;
  onControls: (controls: SelectionFixtureControls | null) => void;
  onPendingSelections: (entries: readonly PendingSelectionEntry[]) => void;
  pendingSelectionText?: string;
}) {
  const {
    completePendingSelectionWithRawFallback,
    pendingSelections,
    removeCapturedPendingSelections,
    reservePendingSelection,
  } = useSelection();
  const { registerSubmissionSettlementHandler } = useMathReaderChatRuntime();
  const removePendingEntries = useCallback(
    (entries: readonly Readonly<{ id: string }>[]) => {
      events.push(`selection-remove:${entries.map(({ id }) => id).join(",")}`);
      removeCapturedPendingSelections(entries.map(({ id }) => id));
    },
    [events, removeCapturedPendingSelections],
  );
  const {
    acknowledgeActiveThreadSelectionHandoff,
    activeThreadSelectionHandoff,
    handoffPendingEntries,
  } = useActiveThreadSelectionHandoffRuntime(removePendingEntries);

  useLayoutEffect(
    () =>
      registerSubmissionSettlementHandler((settlement) => {
        events.push(
          `selection-settlement:${settlement.outcome}:${settlement.submissionId}`,
        );
      }),
    [events, registerSubmissionSettlementHandler],
  );

  useLayoutEffect(() => {
    onActiveThreadSelectionHandoff(activeThreadSelectionHandoff);
  }, [activeThreadSelectionHandoff, onActiveThreadSelectionHandoff]);

  useLayoutEffect(() => {
    onPendingSelections(pendingSelections);
  }, [onPendingSelections, pendingSelections]);

  const addPendingSelection = useCallback(
    (text: string, ready = true) => {
      const admitted = reservePendingSelection({
        backendDocumentId: "fixture-backend-document",
        highlightRegions: [{ page_index: 0, bbox_2d: [0, 0, 10, 10] }],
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
        acknowledgeActiveThreadSelectionHandoff,
        activeThreadSelectionHandoff,
        addDraftToContext: () => null,
        handoffPendingEntries,
        removePendingEntries,
        viewerSelectionDraft: null,
      }}
    >
      <ChatPanel />
    </PdfViewerSelectionContext.Provider>
  );
}

function ProjectKeyedChatPanel({
  events,
  onActiveThreadSelectionHandoff,
  onCapture,
  onSelectionControls,
  onPendingSelections,
  pendingSelectionText,
  workspaceCaptureReadiness,
  workspaceCaptureScope,
}: {
  events: string[];
  onActiveThreadSelectionHandoff: (
    handoff: ActiveThreadSelectionHandoff | null,
  ) => void;
  onCapture: (projectId: string) => MathReaderRunContext["workspaceState"];
  onSelectionControls: (controls: SelectionFixtureControls | null) => void;
  onPendingSelections: (entries: readonly PendingSelectionEntry[]) => void;
  pendingSelectionText?: string;
  workspaceCaptureReadiness: WorkspaceCaptureReadiness;
  workspaceCaptureScope?: Readonly<{
    apiUrl: string;
    projectId: string;
    threadId: string | null;
  }>;
}) {
  const { activeProjectId, apiUrl: scopeApiUrl } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope apiUrl={scopeApiUrl} projectId={activeProjectId}>
      <PdfViewerHighlightContext.Provider value={emptyPdfViewerHighlights}>
        <WorkspaceCaptureRegistration
          onCapture={onCapture}
          readiness={workspaceCaptureReadiness}
          scopeOverride={workspaceCaptureScope}
        />
        <ChatPanelSelectionFixture
          events={events}
          onActiveThreadSelectionHandoff={onActiveThreadSelectionHandoff}
          onControls={onSelectionControls}
          onPendingSelections={onPendingSelections}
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
  activeThreadSelectionHandoff: () => ActiveThreadSelectionHandoff | null;
  addPendingSelection: (text: string, ready?: boolean) => string;
  aborted: Set<string>;
  completePendingSelection: (id: string) => void;
  container: HTMLElement;
  disconnectThreadObservation: (threadId: string) => void;
  forkRequests: string[];
  getCachedThread: (threadId: string) => ChatThread | undefined;
  getCachedMessages: (threadId: string) => PdfChatMessage[] | undefined;
  getCachedDocumentAnchors: (
    documentId: string,
    pageIndex?: number,
  ) => ChatAnchorOverlayRead[] | undefined;
  expirePreDispatchDeadline: () => void;
  events: string[];
  invalidatedQueryKeys: readonly unknown[][];
  invalidateThreadMessages: (threadId: string) => Promise<void>;
  gateNextSubmissionPreparation: () => () => void;
  messageRequests: Array<Readonly<{ before: string | null; threadId: string }>>;
  messageCacheUpdateCount: (threadId: string) => number;
  pendingQueryCount: () => number;
  pendingSelections: () => readonly PendingSelectionEntry[];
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
  observationRequestCount: (threadId: string) => number;
  holdThreadObservationEvents: (threadId: string) => void;
  holdThreadMessages: () => void;
  rejectNavigation: () => void;
  replaceWorkspaceCapture: () => void;
  releaseInitialization: () => void;
  releaseMessages: () => void;
  releaseThreadObservationEvents: (threadId: string) => void;
  releaseProjectThreads: () => void;
  releaseStreamResponse: () => void;
  resolveNavigation: () => void;
  routeUpdates: URLSearchParams[];
  selectRoute: (projectId: string, threadId?: string) => void;
  snapshot: () => RuntimeSnapshot;
  stream: (threadId: string) => ControlledStream;
  streamBodies: ChatStreamRequest[];
  streams: Map<string, ControlledStream>;
  stopRequests: Array<Readonly<{ threadId: string }>>;
  setThreadObservation: (
    threadId: string,
    observation: Readonly<{
      activity: "idle" | "running";
      canonicalRevision?: number;
      messages?: ChatHistoryFixtureMessage[];
    }>,
  ) => void;
  publishThreadObservation: (
    threadId: string,
    observation: Readonly<{
      activity: "idle" | "running";
      canonicalRevision: number;
    }>,
  ) => void;
  setWorkspaceCaptureReadiness: (readiness: WorkspaceCaptureReadiness) => void;
  workspaceCaptureCount: () => number;
}>;

type RuntimeHarnessResponse = Readonly<{
  body?: BodyInit | null;
  headers?: HeadersInit;
  status: number;
}>;

export function renderRuntimeHarness(
  t: TestContext,
  options: Readonly<{
    assistantMessageIds?: readonly string[];
    capturePreDispatchDeadline?: boolean;
    delayInitialization?: boolean;
    delayMessages?: boolean;
    delayProjectThreads?: boolean;
    delayStreamResponse?: boolean;
    delayStreamResponseAfterAdmission?: boolean;
    failInitialization?: boolean;
    forkResponseStatus?: number;
    gateNavigation?: boolean;
    initialProjectId: string;
    initialThreadId?: string;
    initialMessages?: ChatHistoryFixtureMessage[];
    initialRunningThreadIds?: readonly string[];
    initialDocumentAnchors?: readonly Readonly<{
      anchors: ChatAnchorOverlayRead[];
      documentId: string;
      pageIndex?: number;
    }>[];
    messagesResponse?: RuntimeHarnessResponse;
    messagesForRequest?: (
      request: Readonly<{
        before: string | null;
        threadId: string;
      }>,
    ) => ChatHistoryFixtureMessage[] | Promise<ChatHistoryFixtureMessage[]>;
    messagesResponseForRequest?: (
      request: Readonly<{
        before: string | null;
        requestNumber: number;
        threadId: string;
      }>,
    ) =>
      | RuntimeHarnessResponse
      | Promise<RuntimeHarnessResponse | undefined>
      | undefined;
    onStreamRequest?: (
      input: Readonly<{
        body: ChatStreamRequest;
        threadId: string;
      }>,
    ) => void;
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
    streamMessageMetadata?: PdfChatMessage["metadata"];
    streamError?: Readonly<{
      code: string;
      details: Record<string, unknown>;
      message: string;
    }>;
    streamResponseLossByRequest?: readonly (
      "before-admission" | "after-admission" | null
    )[];
    workspaceStateForCapture?: (
      captureNumber: number,
      projectId: string,
    ) => MathReaderRunContext["workspaceState"];
    workspaceStateForRegistration?: (
      registrationNumber: number,
      captureNumber: number,
      projectId: string,
    ) => MathReaderRunContext["workspaceState"];
    workspaceCaptureReadiness?: WorkspaceCaptureReadiness;
    workspaceCaptureScope?: Readonly<{
      apiUrl: string;
      projectId: string;
      threadId: string | null;
    }>;
  }>,
): RuntimeHarness {
  const streams = new Map<string, ControlledStream>();
  const activeStreams = new Set<ControlledStream>();
  const aborted = new Set<string>();
  const deletedThreads = new Set<string>();
  const availableThreads = options.projectThreads ?? defaultThreads;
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
    Readonly<{ before: string | null; threadId: string }>
  > = [];
  const completedTailByThread = new Map<
    string,
    Map<string, readonly [ChatHistoryFixtureMessage, ChatHistoryFixtureMessage]>
  >();
  const canonicalMessagesByThread = new Map<
    string,
    ChatHistoryFixtureMessage[]
  >();
  const canonicalRevisionByThread = new Map<string, number>();
  const observationControllers = new Map<
    string,
    Set<ReadableStreamDefaultController<Uint8Array>>
  >();
  const observationRequestsByThread = new Map<string, number>();
  const heldObservationEvents = new Map<string, Uint8Array[]>();
  const runningThreads = new Set<string>();
  for (const threadId of options.initialRunningThreadIds ?? []) {
    runningThreads.add(threadId);
  }
  const observationEncoder = new TextEncoder();
  const canonicalMessages = (threadId: string): ChatHistoryFixtureMessage[] => {
    let messages = canonicalMessagesByThread.get(threadId);
    if (!messages) {
      messages = [...(options.initialMessages ?? [])];
      canonicalMessagesByThread.set(threadId, messages);
      canonicalRevisionByThread.set(threadId, messages.length);
    }
    return messages;
  };
  const canonicalRevision = (threadId: string): number => {
    canonicalMessages(threadId);
    return canonicalRevisionByThread.get(threadId) ?? 0;
  };
  const historyWireMessage = (message: ChatHistoryFixtureMessage) => {
    const metadata = message.metadata_json;
    if (message.role === "human") {
      return {
        id: message.id,
        role: "human" as const,
        ...(metadata?.selections?.length
          ? { selections: metadata.selections }
          : {}),
        text: message.content,
      };
    }
    const parts = metadata?.ui_parts?.length
      ? metadata.ui_parts
      : message.content
        ? [
            {
              type: "text" as const,
              text: message.content,
              state: "done" as const,
            },
          ]
        : [];
    return {
      id: message.id,
      parts,
      role: "ai" as const,
      ...(metadata?.citation_context
        ? { citation_context: metadata.citation_context }
        : {}),
    };
  };
  const historyPage = (threadId: string) => ({
    canonical_revision: canonicalRevision(threadId),
    has_more: false,
    messages: canonicalMessages(threadId).map(historyWireMessage),
    next_cursor: null,
  });
  const emitObservation = (
    threadId: string,
    override?: Readonly<{
      activity: "idle" | "running";
      canonicalRevision: number;
    }>,
  ) => {
    const encoded = observationEncoder.encode(
      `data: ${JSON.stringify({
        activity:
          override?.activity ??
          (runningThreads.has(threadId) ? "running" : "idle"),
        canonical_revision:
          override?.canonicalRevision ?? canonicalRevision(threadId),
        thread_id: threadId,
      })}\n\n`,
    );
    const heldEvents = heldObservationEvents.get(threadId);
    if (heldEvents) {
      heldEvents.push(encoded);
      return;
    }
    for (const controller of observationControllers.get(threadId) ?? []) {
      try {
        controller.enqueue(encoded);
      } catch {
        observationControllers.get(threadId)?.delete(controller);
      }
    }
  };
  const createRequests: Array<
    Readonly<{
      body: ChatThreadCreate;
      idempotencyKey: string;
      projectId: string;
      threadId: string;
    }>
  > = [];
  const createPayloadByIdempotencyKey = new Map<string, string>();
  const routeUpdates: URLSearchParams[] = [];
  const renameRequests: Array<Readonly<{ threadId: string; title: string }>> =
    [];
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
      queryKeys.documentChatAnchors(
        apiUrl,
        fixture.documentId,
        fixture.pageIndex ?? 0,
        fixture.pageIndex ?? 0,
      ),
      fixture.anchors,
    );
  }
  let latest: RuntimeSnapshot | undefined;
  let testController: ChatRuntimeTestController | null = null;
  let selectRoute: ((projectId: string, threadId?: string) => void) | undefined;
  let replaceWorkspaceCapture: (() => void) | undefined;
  let updateWorkspaceCaptureReadiness:
    ((readiness: WorkspaceCaptureReadiness) => void) | undefined;
  let selectionControls: SelectionFixtureControls | null = null;
  let activeThreadSelectionHandoff: ActiveThreadSelectionHandoff | null = null;
  let latestPendingSelections: readonly PendingSelectionEntry[] = [];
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
  let resolveProjectThreadsGate: (() => void) | undefined;
  let resolveStreamResponseGate: (() => void) | undefined;
  let submissionPreparationGate: Promise<void> | null = null;
  let releaseSubmissionPreparationGate: (() => void) | undefined;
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
  let messagesGate: Promise<void> = Promise.resolve();
  const holdThreadMessages = () => {
    messagesGate = new Promise<void>((resolve) => {
      resolveMessagesGate = resolve;
    });
  };
  if (options.delayMessages) holdThreadMessages();
  const releaseMessages = () => {
    resolveMessagesGate?.();
    resolveMessagesGate = undefined;
    messagesGate = Promise.resolve();
  };
  const projectThreadsGate = options.delayProjectThreads
    ? new Promise<void>((resolve) => {
        resolveProjectThreadsGate = resolve;
      })
    : Promise.resolve();
  const releaseProjectThreads = () => {
    resolveProjectThreadsGate?.();
    resolveProjectThreadsGate = undefined;
  };
  const streamResponseGate =
    options.delayStreamResponse || options.delayStreamResponseAfterAdmission
      ? new Promise<void>((resolve) => {
          resolveStreamResponseGate = resolve;
        })
      : Promise.resolve();
  const releaseStreamResponse = () => {
    resolveStreamResponseGate?.();
    resolveStreamResponseGate = undefined;
  };
  const beforePrepareSendMessagesRequest = async () => {
    await (submissionPreparationGate ?? Promise.resolve());
  };
  const gateNextSubmissionPreparation = () => {
    assert.equal(
      submissionPreparationGate,
      null,
      "Expected no pending submission-preparation gate",
    );
    let resolveGate!: () => void;
    const gate = new Promise<void>((resolve) => {
      resolveGate = resolve;
    });
    submissionPreparationGate = gate;
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      if (submissionPreparationGate === gate) submissionPreparationGate = null;
      if (releaseSubmissionPreparationGate === release) {
        releaseSubmissionPreparationGate = undefined;
      }
      resolveGate();
    };
    releaseSubmissionPreparationGate = release;
    return release;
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
  const originalSetTimeout = globalThis.setTimeout;
  const originalMatchMedia = window.matchMedia;
  let preDispatchDeadline: (() => void) | undefined;
  if (options.capturePreDispatchDeadline) {
    globalThis.setTimeout = ((
      callback: (...callbackArgs: unknown[]) => void,
      delay?: number,
      ...args: unknown[]
    ) => {
      if (delay === 5_000 && typeof callback === "function") {
        preDispatchDeadline = () => callback(...args);
        return 0 as unknown as ReturnType<typeof globalThis.setTimeout>;
      }
      return originalSetTimeout(callback, delay, ...args);
    }) as typeof globalThis.setTimeout;
  }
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
  };
  const handleTestController = (
    controller: ChatRuntimeTestController | null,
  ) => {
    testController = controller;
    if (controller && latest) {
      latest = { ...latest, controller };
    }
  };
  const handleSelectionControls = (
    controls: SelectionFixtureControls | null,
  ) => {
    selectionControls = controls;
  };
  const handleActiveThreadSelectionHandoff = (
    handoff: ActiveThreadSelectionHandoff | null,
  ) => {
    activeThreadSelectionHandoff = handoff;
  };
  const handlePendingSelections = (
    entries: readonly PendingSelectionEntry[],
  ) => {
    latestPendingSelections = entries;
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
    const observationMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/observation$/,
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
      await projectThreadsGate;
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
      let normalizedBody;
      try {
        normalizedBody = normalizeChatThreadCreate(body as ChatThreadCreate);
      } catch (error) {
        if (!(error instanceof ChatThreadCreateMockValidationError)) {
          throw error;
        }
        return Response.json(
          {
            error: {
              code: "chat_workspace_state_invalid",
              message: error.message,
            },
          },
          { status: 422 },
        );
      }
      const operationKey = chatThreadCreationOperationKey(
        capturedProjectId,
        idempotencyKey,
      );
      let createdThread = createdThreadByIdempotencyKey.get(operationKey);
      const payloadFingerprint =
        normalizedChatThreadCreateFingerprint(normalizedBody);
      const originalPayload = createPayloadByIdempotencyKey.get(operationKey);
      if (originalPayload && originalPayload !== payloadFingerprint) {
        return Response.json(
          {
            error: {
              code: "chat_thread_idempotency_conflict",
              message:
                "This idempotency key was already used with another payload.",
            },
          },
          { status: 409 },
        );
      }
      if (!createdThread) {
        const serverThreadId = `99999999-9999-4999-8999-${String(
          createdThreadSequence++,
        ).padStart(12, "0")}`;
        createdThread = {
          ...threadFixture(serverThreadId, capturedProjectId),
          title: normalizedBody.title,
          workspaceState: {
            ...normalizedBody.workspaceState,
          },
        };
        createdThreadByIdempotencyKey.set(operationKey, createdThread);
        createPayloadByIdempotencyKey.set(operationKey, payloadFingerprint);
        ensuredThreads.unshift(createdThread);
      }
      if (!createdThread) {
        throw new Error("Expected the thread fixture to be initialized.");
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
      streams.get(threadId)?.abort();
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
      return Response.json({
        id: thread.id,
        title: body.title,
        updated_at: thread.updated_at,
      });
    }
    if (request.method === "GET" && observationMatch) {
      const threadId = observationMatch[1];
      observationRequestsByThread.set(
        threadId,
        (observationRequestsByThread.get(threadId) ?? 0) + 1,
      );
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            let controllers = observationControllers.get(threadId);
            if (!controllers) {
              controllers = new Set();
              observationControllers.set(threadId, controllers);
            }
            controllers.add(controller);
            emitObservation(threadId);
            request.signal.addEventListener(
              "abort",
              () => controllers?.delete(controller),
              { once: true },
            );
          },
          cancel() {
            // The request abort listener removes this disposable reader.
          },
        }),
        { headers: { "content-type": "text/event-stream" }, status: 200 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      const threadId = url.pathname.split("/")[5];
      const before = url.searchParams.get("before");
      events.push(`messages:${threadId}`);
      const messageRequest = { before, threadId };
      messageRequests.push(messageRequest);
      const requestNumber = messageRequests.length;
      await messagesGate;
      const requestResponse = await options.messagesResponseForRequest?.({
        ...messageRequest,
        requestNumber,
      });
      if (requestResponse) {
        return new Response(requestResponse.body ?? null, {
          headers: requestResponse.headers,
          status: requestResponse.status,
        });
      }
      if (options.messagesForRequest) {
        return Response.json({
          canonical_revision: canonicalRevision(threadId),
          has_more: false,
          messages: (await options.messagesForRequest(messageRequest)).map(
            historyWireMessage,
          ),
          next_cursor: null,
        });
      }
      if (options.messagesResponse) {
        return new Response(options.messagesResponse.body ?? null, {
          headers: options.messagesResponse.headers,
          status: options.messagesResponse.status,
        });
      }
      return Response.json(historyPage(threadId));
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
      streams.get(threadId)?.abort();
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
      ) as Record<string, unknown>;
      postThreadIds.push(threadId);
      streamRequests.push({
        bodyThreadId: body.id,
        pathThreadId: threadId,
      });
      const streamBody = body as ChatStreamRequest;
      streamBodies.push(streamBody);
      options.onStreamRequest?.({ body: streamBody, threadId });
      events.push(`post:${threadId}`);
      if (options.delayStreamResponse) await streamResponseGate;
      const responseLoss =
        options.streamResponseLossByRequest?.[streamBodies.length - 1];
      if (responseLoss === "before-admission") {
        throw new TypeError("Synthetic POST response loss before admission.");
      }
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
        if (streamBody.command === "submit") {
          return `server-human-${streamBodies.length}`;
        }
        if (streamBody.command === "edit") {
          return streamBody.targetMessageId;
        }
        const completedTail = [
          ...(completedTailByThread.get(threadId)?.values() ?? []),
        ].find(([, assistant]) => assistant.id === streamBody.targetMessageId);
        if (completedTail) return completedTail[0].id;
        const targetIndex = (options.initialMessages ?? []).findIndex(
          (message) => message.id === streamBody.targetMessageId,
        );
        return targetIndex > 0 &&
          options.initialMessages?.[targetIndex - 1]?.role === "human"
          ? options.initialMessages[targetIndex - 1]!.id
          : streamBody.targetMessageId;
      })();
      const humanMessage = (() => {
        if (streamBody.command === "submit" || streamBody.command === "edit") {
          return historyMessage(
            threadId,
            cursorMessageId,
            "human",
            streamBody.text,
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
      const currentCanonical = canonicalMessages(threadId);
      const humanIndex = currentCanonical.findIndex(
        (message) => message.id === cursorMessageId,
      );
      currentCanonical.splice(
        humanIndex < 0 ? currentCanonical.length : humanIndex,
        humanIndex < 0 ? 0 : currentCanonical.length - humanIndex,
        humanMessage,
      );
      canonicalRevisionByThread.set(threadId, canonicalRevision(threadId) + 1);
      runningThreads.add(threadId);
      emitObservation(threadId);
      const controlled = createControlledStream(
        threadId,
        assistantMessageId,
        request.signal,
        streams,
        activeStreams,
        () => {
          aborted.add(threadId);
          events.push(`abort:${threadId}`);
          runningThreads.delete(threadId);
          emitObservation(threadId);
        },
        (assistantText) => {
          const assistantMessage = historyMessage(
            threadId,
            assistantMessageId,
            "ai",
            assistantText,
          );
          let tails = completedTailByThread.get(threadId);
          if (!tails) {
            tails = new Map();
            completedTailByThread.set(threadId, tails);
          }
          tails.set(cursorMessageId, [humanMessage, assistantMessage]);
          const messages = canonicalMessages(threadId);
          const canonicalHumanIndex = messages.findIndex(
            (message) => message.id === cursorMessageId,
          );
          messages.splice(
            canonicalHumanIndex < 0 ? messages.length : canonicalHumanIndex,
            canonicalHumanIndex < 0 ? 0 : messages.length - canonicalHumanIndex,
            humanMessage,
            assistantMessage,
          );
          canonicalRevisionByThread.set(
            threadId,
            canonicalRevision(threadId) + 1,
          );
          runningThreads.delete(threadId);
          emitObservation(threadId);
        },
        { messageMetadata: options.streamMessageMetadata },
      );
      if (cleanupStarted) controlled.stream.abort();
      if (options.delayStreamResponseAfterAdmission) await streamResponseGate;
      if (responseLoss === "after-admission") {
        throw new TypeError("Synthetic POST response loss after admission.");
      }
      return controlled.response;
    }
    return new Response(`Unexpected ${request.method} ${url.pathname}`, {
      status: 500,
    });
  };

  function TestTree() {
    const [searchParams, setSearchParams] = useState(initialSearchParams);
    const [workspaceRegistration, setWorkspaceRegistration] = useState(0);
    const [workspaceCaptureReadiness, setWorkspaceCaptureReadiness] = useState(
      options.workspaceCaptureReadiness ?? "ready",
    );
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
    useEffect(() => {
      updateWorkspaceCaptureReadiness = setWorkspaceCaptureReadiness;
      return () => {
        updateWorkspaceCaptureReadiness = undefined;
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
                  beforePrepareSendMessagesRequest,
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
                        events,
                        onActiveThreadSelectionHandoff:
                          handleActiveThreadSelectionHandoff,
                        onCapture: handleWorkspaceCapture,
                        onPendingSelections: handlePendingSelections,
                        onSelectionControls: handleSelectionControls,
                        pendingSelectionText: options.pendingSelectionText,
                        workspaceCaptureReadiness,
                        workspaceCaptureScope: options.workspaceCaptureScope,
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
        releaseProjectThreads();
        releaseSubmissionPreparationGate?.();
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
      globalThis.setTimeout = originalSetTimeout;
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
    activeThreadSelectionHandoff: () => activeThreadSelectionHandoff,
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
    disconnectThreadObservation: (threadId) => {
      const controllers = observationControllers.get(threadId);
      observationControllers.delete(threadId);
      for (const controller of controllers ?? []) controller.close();
    },
    events,
    expirePreDispatchDeadline: () => {
      const deadline = preDispatchDeadline;
      preDispatchDeadline = undefined;
      assert.ok(deadline, "Expected a pending pre-dispatch deadline");
      deadline();
    },
    gateNextSubmissionPreparation,
    forkRequests,
    getCachedThread: (threadId) =>
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, canonicalThreadId(threadId)),
      ),
    getCachedDocumentAnchors: (documentId, pageIndex = 0) =>
      queryClient.getQueryData<ChatAnchorOverlayRead[]>(
        queryKeys.documentChatAnchors(apiUrl, documentId, pageIndex, pageIndex),
      ),
    getCachedMessages: (threadId) =>
      queryClient.getQueryData<CanonicalChatHistory>(
        queryKeys.threadMessages(apiUrl, canonicalThreadId(threadId)),
      )?.messages,
    invalidatedQueryKeys,
    holdThreadObservationEvents: (threadId) => {
      assert.equal(heldObservationEvents.has(threadId), false);
      heldObservationEvents.set(threadId, []);
    },
    holdThreadMessages,
    invalidateThreadMessages: (threadId) =>
      queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.threadMessages(apiUrl, canonicalThreadId(threadId)),
      }),
    messageCacheUpdateCount: (threadId) =>
      queryClient.getQueryState(
        queryKeys.threadMessages(apiUrl, canonicalThreadId(threadId)),
      )?.dataUpdateCount ?? 0,
    messageRequests,
    pendingQueryCount: () => queryClient.isFetching(),
    pendingSelections: () => latestPendingSelections,
    navigationAttempts,
    observationRequestCount: (threadId) =>
      observationRequestsByThread.get(threadId) ?? 0,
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
    releaseThreadObservationEvents: (threadId) => {
      const chunks = heldObservationEvents.get(threadId);
      assert.ok(chunks);
      heldObservationEvents.delete(threadId);
      const byteLength = chunks.reduce(
        (total, chunk) => total + chunk.byteLength,
        0,
      );
      const encoded = new Uint8Array(byteLength);
      let offset = 0;
      for (const chunk of chunks) {
        encoded.set(chunk, offset);
        offset += chunk.byteLength;
      }
      for (const controller of observationControllers.get(threadId) ?? []) {
        controller.enqueue(encoded);
      }
    },
    releaseProjectThreads,
    releaseStreamResponse,
    resolveNavigation: () => {
      assert.ok(resolvePendingNavigation);
      resolvePendingNavigation();
    },
    routeUpdates,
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
    setThreadObservation: (threadId, observation) => {
      if (observation.messages) {
        canonicalMessagesByThread.set(threadId, [...observation.messages]);
      }
      if (observation.canonicalRevision !== undefined) {
        canonicalRevisionByThread.set(threadId, observation.canonicalRevision);
      }
      if (observation.activity === "running") runningThreads.add(threadId);
      else runningThreads.delete(threadId);
      emitObservation(threadId);
    },
    publishThreadObservation: (threadId, observation) => {
      emitObservation(threadId, observation);
    },
    setWorkspaceCaptureReadiness: (readiness) => {
      assert.ok(updateWorkspaceCaptureReadiness);
      updateWorkspaceCaptureReadiness(readiness);
    },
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
