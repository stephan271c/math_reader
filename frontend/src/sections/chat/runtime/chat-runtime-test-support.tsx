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
import { useAui, useAuiState } from "@assistant-ui/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type {
  ChatStreamRequest,
  ChatThreadCreate,
  ProjectDocumentSummaryPageRead,
  ProjectDocumentSummaryRead,
  ReasoningControlRead,
} from "@/lib/api-client/types.gen";
import type { ChatAnchorOverlayRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { chatDraftStore } from "@/lib/chat/drafts";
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
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  useRegisterWorkspaceCapture,
  useWorkspaceCaptureReadiness,
  type WorkspaceCaptureReadiness,
} from "@/sections/chat/run/chat-surface-context";
import type { ActiveThreadSelectionHandoff } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";
import { PdfViewerAdapterRuntime } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-runtime";
import { PdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { PdfViewerUploadRuntime } from "@/sections/pdf-viewer/upload/pdf-viewer-upload-runtime";
import type { PendingSelectionEntry } from "@/providers/selection";
import {
  ChatRuntimeProvider,
  type MathReaderRunContext,
  useMathReaderChatThreadPresentation,
} from "./chat-runtime-provider";
import type { ChatThreadPresentation } from "./chat-thread-presentation";
import {
  type ChatStopScheduler,
  type ResumableChatSessionDependencies,
} from "./resumable-chat-session";
import {
  ChatRuntimeHighlightOwnerProvider,
  ChatRuntimeSelectionFixture,
  type SelectionFixtureControls,
} from "./chat-runtime-selection-test-fixture";
import {
  createChatRuntimeHighlightOwnerHarness,
  type ChatRuntimeHighlightOwnerHarness,
} from "./chat-runtime-highlight-test-harness";
import {
  createControlledStream,
  type ControlledStream,
} from "./chat-runtime-controlled-stream-test-support";
import {
  apiUrl,
  boundedWait,
  canonicalHistoryMessageId,
  defaultThreads,
  historyMessage,
  type ChatHistoryFixtureMessage,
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
  canonicalHistoryMessageId,
  historyMessage,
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
import { createObservationTestServer } from "./chat-runtime-observation-test-server";
import { createRetainedStreamTestServer } from "./chat-runtime-retained-stream-test-server";
import {
  useSessionCleanup,
  type SessionCleanupActions,
} from "./session-chat-runtime";

ensureCssModuleHooks();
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
const OptionalChildrenWorkspaceScopeProvider =
  WorkspaceScopeProvider as ComponentType<{
    apiUrl?: string;
    children?: ReactNode;
  }>;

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
  presentation: ChatThreadPresentation;
  projectId: string;
  workspaceCaptureReadiness: WorkspaceCaptureReadiness;
}>;

type ProbeSnapshot = RuntimeSnapshot;

function Probe({ onSnapshot }: { onSnapshot: (value: ProbeSnapshot) => void }) {
  const aui = useAui();
  const runtime = aui.threads().__internal_getAssistantRuntime?.();
  if (!runtime) throw new Error("Expected the mounted assistant runtime.");
  const controller = useMemo(
    () => createChatRuntimeTestController(runtime),
    [runtime],
  );
  const actions = useSessionCleanup();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const presentation = useMathReaderChatThreadPresentation(localThreadId);
  const workspaceCaptureReadiness = useWorkspaceCaptureReadiness();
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
      controller,
      deleteThread,
      localThreadId,
      presentation,
      projectId: activeProjectId,
      workspaceCaptureReadiness,
    });
  }, [
    actions,
    activeProjectId,
    controller,
    deleteThread,
    localThreadId,
    onSnapshot,
    presentation,
    workspaceCaptureReadiness,
  ]);
  return null;
}

function ProjectKeyedProbe({
  onSnapshot,
}: {
  onSnapshot: (value: ProbeSnapshot) => void;
}) {
  const { activeProjectId } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope projectId={activeProjectId}>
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
    projectId: string;
    threadId: string | null;
  }>;
}) {
  const registerWorkspaceCapture = useRegisterWorkspaceCapture();
  const { activeProjectId: projectId, threadId } = useWorkspaceScope();
  const capture = useCallback(() => {
    return {
      payload: onCapture(projectId),
      scope: scopeOverride ?? {
        projectId,
        threadId: threadId ?? null,
      },
    };
  }, [onCapture, projectId, scopeOverride, threadId]);

  useLayoutEffect(() => {
    return registerWorkspaceCapture({
      captureWorkspace: readiness === "ready" ? capture : null,
      readiness,
    });
  }, [capture, readiness, registerWorkspaceCapture]);
  return null;
}

function ProjectKeyedWorkspaceCaptureRegistration({
  onCapture,
  readiness,
  scopeOverride,
}: ComponentProps<typeof WorkspaceCaptureRegistration>) {
  const { activeProjectId } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope projectId={activeProjectId}>
      <WorkspaceCaptureRegistration
        onCapture={onCapture}
        readiness={readiness}
        scopeOverride={scopeOverride}
      />
    </WorkspaceSelectionScope>
  );
}

function ProjectKeyedChatPanel({
  events,
  highlightOwnerHarness,
  onActiveThreadSelectionHandoff,
  onCapture,
  onSelectionControls,
  onPendingSelections,
  pendingSelectionText,
  workspaceCaptureReadiness,
  workspaceCaptureScope,
}: {
  events: string[];
  highlightOwnerHarness: ChatRuntimeHighlightOwnerHarness;
  onActiveThreadSelectionHandoff: (
    handoff: ActiveThreadSelectionHandoff | null,
  ) => void;
  onCapture: (projectId: string) => MathReaderRunContext["workspaceState"];
  onSelectionControls: (controls: SelectionFixtureControls | null) => void;
  onPendingSelections: (entries: readonly PendingSelectionEntry[]) => void;
  pendingSelectionText?: string;
  workspaceCaptureReadiness: WorkspaceCaptureReadiness;
  workspaceCaptureScope?: Readonly<{
    projectId: string;
    threadId: string | null;
  }>;
}) {
  const { activeProjectId } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope projectId={activeProjectId}>
      <ChatRuntimeHighlightOwnerProvider harness={highlightOwnerHarness}>
        <WorkspaceCaptureRegistration
          onCapture={onCapture}
          readiness={workspaceCaptureReadiness}
          scopeOverride={workspaceCaptureScope}
        />
        <ChatRuntimeSelectionFixture
          events={events}
          onActiveThreadSelectionHandoff={onActiveThreadSelectionHandoff}
          onControls={onSelectionControls}
          onPendingSelections={onPendingSelections}
          pendingSelectionText={pendingSelectionText}
        >
          <ChatPanel />
        </ChatRuntimeSelectionFixture>
      </ChatRuntimeHighlightOwnerProvider>
    </WorkspaceSelectionScope>
  );
}

function ProjectNavigation() {
  const { activeProjectId } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope projectId={activeProjectId}>
      <ProjectActionsProvider>
        <PdfViewerAdapterRuntime>
          <PdfViewerUploadRuntime>
            <PdfViewerIdentityRuntime>
              <NavigationSidebar onCollapse={() => undefined} />
            </PdfViewerIdentityRuntime>
          </PdfViewerUploadRuntime>
        </PdfViewerAdapterRuntime>
      </ProjectActionsProvider>
    </WorkspaceSelectionScope>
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
  getCachedProjectDocuments: (
    projectId: string,
  ) => ProjectDocumentSummaryRead[] | undefined;
  getCachedProjectDocumentsPagination: (
    projectId: string,
  ) => string | null | undefined;
  getCachedDocumentAnchors: (
    documentId: string,
    pageIndex?: number,
  ) => ChatAnchorOverlayRead[] | undefined;
  expirePreDispatchDeadline: () => void;
  events: string[];
  invalidatedQueryKeys: readonly unknown[][];
  highlightOwnerRefs: ChatRuntimeHighlightOwnerHarness["ownerRefs"];
  invalidateThreadMessages: (threadId: string) => Promise<void>;
  gateNextPreDispatch: () => () => void;
  messageRequests: Array<Readonly<{ before: string | null; threadId: string }>>;
  messageCacheUpdateCount: (threadId: string) => number;
  pendingQueryCount: () => number;
  pendingSelections: () => readonly PendingSelectionEntry[];
  visibleHighlightRefs: ChatRuntimeHighlightOwnerHarness["visibleRefs"];
  postThreadIds: string[];
  resumeRequests: Array<Readonly<{ streamId: string; threadId: string }>>;
  resumeCursors: number[];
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
  remountRuntime: () => void;
  replaceWorkspaceCapture: () => void;
  releaseInitialization: () => void;
  releaseMessages: () => void;
  releaseThreadObservationEvents: (threadId: string) => void;
  releaseProjectThreads: () => void;
  releaseStreamResponse: () => void;
  resolveNavigation: () => void;
  routeUpdates: URLSearchParams[];
  selectApiUrl: (apiUrl: string) => void;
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
  setThreadMessages: (
    threadId: string,
    messages: readonly ChatHistoryFixtureMessage[],
    canonicalRevision: number,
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
    abortActiveOnStop?: boolean;
    assistantMessageIds?: readonly string[];
    enablePreDispatchControl?: boolean;
    delayInitialization?: boolean;
    delayMessages?: boolean;
    delayProjectThreads?: boolean;
    delayStreamResponse?: boolean;
    delayStreamResponseAfterAdmission?: boolean;
    failInitialization?: boolean;
    forkResponseStatus?: number;
    gateNavigation?: boolean;
    handleFetch?: (request: Request) => Promise<Response | undefined>;
    initialApiUrl?: string;
    initialProjectId: string;
    initialThreadId?: string;
    initialMessages?: ChatHistoryFixtureMessage[];
    defaultReasoningEffort?: ReasoningControlRead["default"];
    modelReasoningControl?: ReasoningControlRead;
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
    registerWorkspaceCapture?: boolean;
    runtimeChildren?: ReactNode;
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
    scriptedStreamLifecycle?: boolean;
    streamIds?: readonly string[];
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
  const highlightOwnerHarness = createChatRuntimeHighlightOwnerHarness();
  const forkRequests: string[] = [];
  const invalidatedQueryKeys: unknown[][] = [];
  const navigationAttempts: string[] = [];
  const postThreadIds: string[] = [];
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
  const runningThreads = new Set<string>();
  for (const threadId of options.initialRunningThreadIds ?? []) {
    runningThreads.add(threadId);
  }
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
        parts: message.parts,
        role: "human" as const,
        ...(metadata?.selections?.length
          ? { selections: metadata.selections }
          : {}),
      };
    }
    const parts = message.parts.map((part) => {
      if (
        part.type.startsWith("tool-") &&
        "state" in part &&
        part.state === "output-available" &&
        "input" in part &&
        "title" in part &&
        "toolCallId" in part
      ) {
        return {
          ...(part.id ? { id: part.id } : {}),
          input: part.input,
          state: part.state,
          title: part.title,
          toolCallId: part.toolCallId,
          type: part.type,
        };
      }
      return part;
    });
    return {
      id: message.id,
      parts,
      role: "ai" as const,
      ...(message.citation_context
        ? { citation_context: message.citation_context }
        : {}),
    };
  };
  const historyPage = (threadId: string) => ({
    canonical_revision: canonicalRevision(threadId),
    has_more: false,
    messages: canonicalMessages(threadId).map(historyWireMessage),
    next_cursor: null,
  });
  const observationServer = createObservationTestServer((threadId) => ({
    activity: runningThreads.has(threadId) ? "running" : "idle",
    canonicalRevision: canonicalRevision(threadId),
  }));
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
        fixture.documentId,
        fixture.pageIndex ?? 0,
        fixture.pageIndex ?? 0,
      ),
      fixture.anchors,
    );
  }
  let latest: RuntimeSnapshot | undefined;
  const retainedStreamServer = createRetainedStreamTestServer({
    abortActive: (threadId) => streams.get(threadId)?.abort(),
    abortActiveOnStop: options.abortActiveOnStop,
    events,
    onResumeRequest: options.onResumeRequest,
    readMessages: (threadId) => {
      try {
        return (
          latest?.controller.observation.getThread(threadId).messages ?? []
        ).map((message) => ({ id: message.id, role: message.role }));
      } catch {
        return [];
      }
    },
    resumeResponse: options.resumeResponse,
    stopResponse: options.stopResponse,
  });
  let selectRoute: ((projectId: string, threadId?: string) => void) | undefined;
  let selectApiUrl: ((apiUrl: string) => void) | undefined;
  let remountRuntime: (() => void) | undefined;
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
  let persistedAgentChatSelection = {
    providerSlug: "provider-test",
    remoteModelId: "model-test-remote",
    reasoningEffort: options.defaultReasoningEffort ?? null,
  };
  let projectThreadRefetchFailuresAfterDelete =
    options.projectThreadRefetchFailuresAfterDelete ?? 0;
  let resolveInitializationGate: (() => void) | undefined;
  let resolveMessagesGate: (() => void) | undefined;
  let resolveProjectThreadsGate: (() => void) | undefined;
  let resolveStreamResponseGate: (() => void) | undefined;
  type PreDispatchGate = Readonly<{
    promise: Promise<void>;
    resolve: () => void;
  }>;
  const activePreDispatchGates = new Set<PreDispatchGate>();
  const pendingPreDispatchDeadlines = new Set<() => void>();
  let nextPreDispatchGate: PreDispatchGate | null = null;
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
  const gateNextPreDispatch = () => {
    assert.equal(
      options.enablePreDispatchControl,
      true,
      "Pre-dispatch control must be enabled explicitly for this harness",
    );
    assert.equal(
      nextPreDispatchGate,
      null,
      "Expected no pending pre-dispatch gate",
    );
    let resolveGatePromise!: () => void;
    const promise = new Promise<void>((resolve) => {
      resolveGatePromise = resolve;
    });
    const gate: PreDispatchGate = {
      promise,
      resolve: resolveGatePromise,
    };
    nextPreDispatchGate = gate;
    activePreDispatchGates.add(gate);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      if (nextPreDispatchGate === gate) {
        nextPreDispatchGate = null;
      }
      activePreDispatchGates.delete(gate);
      gate.resolve();
    };
  };
  const preDispatchScheduler: ChatStopScheduler = {
    schedule(callback, delayMs) {
      assert.equal(delayMs, 5_000);
      pendingPreDispatchDeadlines.add(callback);
      return () => pendingPreDispatchDeadlines.delete(callback);
    },
  };
  const resumableChatSessionDependencies:
    ResumableChatSessionDependencies | undefined =
    options.enablePreDispatchControl
      ? {
          beforeDispatch: async () => {
            const gate = nextPreDispatchGate;
            nextPreDispatchGate = null;
            await gate?.promise;
          },
          preDispatchScheduler,
        }
      : undefined;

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
    latest = snapshot;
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
    const handledResponse = await options.handleFetch?.(request);
    if (handledResponse) return handledResponse;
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

    if (request.method === "GET" && url.pathname === "/api/v1/llm/providers") {
      return Response.json([
        {
          default_base_url: "https://models.test/v1",
          display_name: "Test Provider",
          slug: "provider-test",
          supports_manual_models: false,
        },
      ]);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/llm/route-options"
    ) {
      return Response.json({
        models: [
          {
            api_protocol: "chat_completions",
            model_display_name: "Test Model",
            provider_display_name: "Test Provider",
            provider_slug: "provider-test",
            reasoning_control: options.modelReasoningControl ?? null,
            remote_model_id: "model-test-remote",
          },
          {
            api_protocol: "chat_completions",
            model_display_name: "Alternate Test Model",
            provider_display_name: "Test Provider",
            provider_slug: "provider-test",
            reasoning_control: null,
            remote_model_id: "model-alternate-remote",
          },
        ],
      });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/llm/providers/provider-test/connection"
    ) {
      return Response.json({
        base_url_override: null,
        configured: true,
        enabled: true,
      });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/llm/providers/provider-test/models"
    ) {
      return Response.json({
        models: [
          {
            available: true,
            reasoning_control: options.modelReasoningControl ?? null,
            editable: false,
            display_name: "Test Model",
            remote_model_id: "model-test-remote",
          },
          {
            available: true,
            reasoning_control: null,
            editable: false,
            display_name: "Alternate Test Model",
            remote_model_id: "model-alternate-remote",
          },
        ],
      });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/llm/task-selections"
    ) {
      return Response.json([
        {
          available: true,
          configured: true,
          modelDisplayName:
            persistedAgentChatSelection.remoteModelId === "model-test-remote"
              ? "Test Model"
              : "Alternate Test Model",
          providerDisplayName: "Test Provider",
          ...persistedAgentChatSelection,
          taskKind: "agent_chat",
        },
      ]);
    }
    if (
      request.method === "PUT" &&
      url.pathname === "/api/v1/llm/task-selections/agent_chat"
    ) {
      const payload =
        (await request.json()) as typeof persistedAgentChatSelection;
      persistedAgentChatSelection = payload;
      return Response.json({
        available: true,
        configured: true,
        modelDisplayName:
          payload.remoteModelId === "model-test-remote"
            ? "Test Model"
            : "Alternate Test Model",
        providerDisplayName: "Test Provider",
        ...persistedAgentChatSelection,
        taskKind: "agent_chat",
      });
    }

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
      const page = {
        items: [],
        next_cursor: null,
      } satisfies ProjectDocumentSummaryPageRead;
      return Response.json(page);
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
      return observationServer.handle(request, threadId);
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
      return retainedStreamServer.handleResume(
        threadId,
        streamId,
        url.searchParams.get("cursor"),
      );
    }
    if (request.method === "DELETE" && activeStreamMatch) {
      const [, threadId] = activeStreamMatch;
      return retainedStreamServer.handleStop(threadId);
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
          return canonicalHistoryMessageId(
            `server-human-${streamBodies.length}`,
          );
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
      if (!options.scriptedStreamLifecycle) {
        const currentCanonical = canonicalMessages(threadId);
        const humanIndex = currentCanonical.findIndex(
          (message) => message.id === cursorMessageId,
        );
        currentCanonical.splice(
          humanIndex < 0 ? currentCanonical.length : humanIndex,
          humanIndex < 0 ? 0 : currentCanonical.length - humanIndex,
          humanMessage,
        );
        canonicalRevisionByThread.set(
          threadId,
          canonicalRevision(threadId) + 1,
        );
        runningThreads.add(threadId);
        observationServer.emit(threadId);
      }
      const controlled = createControlledStream(
        threadId,
        assistantMessageId,
        request.signal,
        streams,
        activeStreams,
        () => {
          aborted.add(threadId);
          events.push(`abort:${threadId}`);
          if (!options.scriptedStreamLifecycle) {
            runningThreads.delete(threadId);
            observationServer.emit(threadId);
          }
        },
        (assistantText) => {
          if (options.scriptedStreamLifecycle) return;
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
          observationServer.emit(threadId);
        },
        {
          messageMetadata: options.streamMessageMetadata,
          streamId: options.streamIds?.[streamBodies.length - 1],
        },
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
    const [scopeApiUrl, setScopeApiUrl] = useState(
      options.initialApiUrl ?? apiUrl,
    );
    const [searchParams, setSearchParams] = useState(initialSearchParams);
    const [runtimeMount, setRuntimeMount] = useState(0);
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
      remountRuntime = () => setRuntimeMount((current) => current + 1);
      return () => {
        remountRuntime = undefined;
      };
    }, []);
    useEffect(() => {
      selectApiUrl = setScopeApiUrl;
      return () => {
        selectApiUrl = undefined;
      };
    }, []);
    useEffect(() => {
      selectRoute = (nextProjectId, nextThreadId) => {
        setSearchParams(
          new URLSearchParams({
            apiUrl: scopeApiUrl,
            projectId: nextProjectId,
            ...(nextThreadId ? { threadId: nextThreadId } : {}),
          }),
        );
      };
      return () => {
        selectRoute = undefined;
      };
    }, [scopeApiUrl]);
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
            OptionalChildrenWorkspaceScopeProvider,
            { apiUrl: scopeApiUrl },
            createElement(
              WorkspaceNavigationProvider,
              { onChatThreadNavigation },
              createElement(
                ChatRuntimeProvider,
                { key: runtimeMount, resumableChatSessionDependencies },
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
                        highlightOwnerHarness,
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
                    ? createElement(
                        PdfViewerHighlightContext.Provider,
                        {
                          value: {
                            clearTransientHighlightOwner: () => true,
                            navigateBackendDocumentRegions: async () => ({ status: "applied" as const, viewerDocumentId: "viewer-test" }),
                            highlightBackendDocumentRegions: async () => true,
                            reserveDocumentHighlightFocus: () => ({
                              isCurrent: () => true,
                            }),
                          },
                        },
                        createElement(MessageList, {
                          assistantRendering: {
                            apiUrl: scopeApiUrl,
                          },
                          chatStarted: true,
                          createEditRunContext: () =>
                            runConfig.custom.mathReader,
                          footer: options.registerWorkspaceCapture
                            ? createElement(
                                ProjectKeyedWorkspaceCaptureRegistration,
                                {
                                  onCapture: handleWorkspaceCapture,
                                  readiness: workspaceCaptureReadiness,
                                  scopeOverride: options.workspaceCaptureScope,
                                },
                              )
                            : null,
                          onFork: () => undefined,
                          projectDocuments: [],
                        }),
                      )
                    : null,
                  options.runtimeChildren ?? null,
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
        nextPreDispatchGate = null;
        for (const gate of activePreDispatchGates) gate.resolve();
        activePreDispatchGates.clear();
        releaseStreamResponse();
        resolvePendingNavigation?.();
        abortControlledStreams();
        cancelKnownRuns();
        abortControlledStreams();
        view.unmount();
        await Promise.resolve();
      });
    } finally {
      for (const projectId of new Set([
        projectA,
        projectB,
        options.initialProjectId,
      ])) {
        if (projectId) chatDraftStore.deleteProject(projectId);
      }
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
      highlightOwnerHarness.controller.dispose();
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
      observationServer.disconnect(threadId);
    },
    events,
    expirePreDispatchDeadline: () => {
      assert.equal(
        pendingPreDispatchDeadlines.size,
        1,
        "Expected exactly one pending pre-dispatch deadline",
      );
      const [deadline] = pendingPreDispatchDeadlines;
      assert.ok(deadline);
      deadline();
    },
    gateNextPreDispatch,
    forkRequests,
    getCachedThread: (threadId) =>
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(canonicalThreadId(threadId)),
      ),
    getCachedDocumentAnchors: (documentId, pageIndex = 0) =>
      queryClient.getQueryData<ChatAnchorOverlayRead[]>(
        queryKeys.documentChatAnchors(documentId, pageIndex, pageIndex),
      ),
    getCachedMessages: (threadId) =>
      queryClient.getQueryData<CanonicalChatHistory>(
        queryKeys.threadMessages(canonicalThreadId(threadId)),
      )?.messages,
    getCachedProjectDocuments: (projectId) =>
      queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
        queryKeys.projectDocuments(projectId),
      ),
    getCachedProjectDocumentsPagination: (projectId) =>
      queryClient.getQueryData<string | null>(
        queryKeys.projectDocumentsPagination(projectId),
      ),
    invalidatedQueryKeys,
    highlightOwnerRefs: highlightOwnerHarness.ownerRefs,
    holdThreadObservationEvents: (threadId) => {
      observationServer.hold(threadId);
    },
    holdThreadMessages,
    invalidateThreadMessages: (threadId) =>
      queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.threadMessages(canonicalThreadId(threadId)),
      }),
    messageCacheUpdateCount: (threadId) =>
      queryClient.getQueryState(
        queryKeys.threadMessages(canonicalThreadId(threadId)),
      )?.dataUpdateCount ?? 0,
    messageRequests,
    pendingQueryCount: () => queryClient.isFetching(),
    pendingSelections: () => latestPendingSelections,
    visibleHighlightRefs: highlightOwnerHarness.visibleRefs,
    navigationAttempts,
    observationRequestCount: (threadId) =>
      observationServer.requestCount(threadId),
    postThreadIds,
    resumeRequests: retainedStreamServer.resumeRequests,
    resumeCursors: retainedStreamServer.resumeCursors,
    resumeSnapshots: retainedStreamServer.resumeSnapshots,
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
    remountRuntime: () => {
      assert.ok(remountRuntime);
      remountRuntime();
    },
    releaseInitialization,
    releaseMessages,
    releaseThreadObservationEvents: (threadId) =>
      observationServer.release(threadId),
    releaseProjectThreads,
    releaseStreamResponse,
    resolveNavigation: () => {
      assert.ok(resolvePendingNavigation);
      resolvePendingNavigation();
    },
    routeUpdates,
    selectApiUrl: (nextApiUrl) => {
      assert.ok(selectApiUrl);
      selectApiUrl(nextApiUrl);
    },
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
    stopRequests: retainedStreamServer.stopRequests,
    setThreadObservation: (threadId, observation) => {
      if (observation.messages) {
        canonicalMessagesByThread.set(threadId, [...observation.messages]);
      }
      if (observation.canonicalRevision !== undefined) {
        canonicalRevisionByThread.set(threadId, observation.canonicalRevision);
      }
      if (observation.activity === "running") runningThreads.add(threadId);
      else runningThreads.delete(threadId);
      observationServer.emit(threadId);
    },
    setThreadMessages: (threadId, messages, canonicalRevision) => {
      canonicalMessagesByThread.set(threadId, [...messages]);
      canonicalRevisionByThread.set(threadId, canonicalRevision);
    },
    publishThreadObservation: (threadId, observation) => {
      observationServer.emit(threadId, observation);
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
