import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import {
  Fragment,
  createElement,
  useCallback,
  useEffect,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  useAssistantRuntime,
  useAuiState,
  type AssistantRuntime,
} from "@assistant-ui/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ChatThread } from "@/lib/chat/types";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { MessageList } from "@/sections/chat/messages/message-list";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";
import {
  ChatRuntimeProvider,
  type MathReaderRunContext,
  useMathReaderChatRuntime,
} from "./chat-runtime-provider";
import {
  useSessionChatRuntimeDestructiveActions,
  type SessionChatRuntimeDestructiveActions,
} from "./session-chat-runtime";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & { children?: ReactNode };

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

const apiUrl = "http://api.test";
const now = "2026-07-19T12:00:00.000Z";
const projectA = "project-a";
const projectB = "project-b";
const threadA = "11111111-1111-4111-8111-111111111111";
const threadB = "22222222-2222-4222-8222-222222222222";
const threadC = "33333333-3333-4333-8333-333333333333";
const boundedWait = { interval: 10, timeout: 1_000 } as const;
const runConfig = {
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

function threadFixture(id: string, projectId: string): ChatThread {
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
  messageId: string,
  signal: AbortSignal,
  streams: Map<string, ControlledStream>,
  activeStreams: Set<ControlledStream>,
  onAbort: () => void,
): Readonly<{ response: Response; stream: ControlledStream }> {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined;
  let settled = false;
  const enqueue = (chunk: unknown) => {
    if (settled || !controller) return;
    controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));
  };
  const release = () => {
    signal.removeEventListener("abort", abort);
    activeStreams.delete(controlledStream);
    if (streams.get(messageId) === controlledStream) streams.delete(messageId);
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
      enqueue({ type: "start", messageId });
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
      settled = true;
      release();
      controller?.close();
    },
    pushText: (text) =>
      enqueue({ type: "text-delta", id: "text-1", delta: text }),
  };
  streams.set(messageId, controlledStream);
  activeStreams.add(controlledStream);
  if (signal.aborted) abort();
  else signal.addEventListener("abort", abort, { once: true });
  return {
    response: new Response(stream, {
      headers: {
        "content-type": "text/event-stream",
        "x-vercel-ai-ui-message-stream": "v1",
      },
      status: 200,
    }),
    stream: controlledStream,
  };
}

function selectedMessageText(runtime: AssistantRuntime): string {
  return runtime.thread
    .getState()
    .messages.flatMap(
      (message) =>
        message.content as readonly { type: string; text?: string }[],
    )
    .filter((part) => part.type === "text")
    .map((part) => part.text ?? "")
    .join("|");
}

type RuntimeSnapshot = Readonly<{
  actions: SessionChatRuntimeDestructiveActions;
  deleteThread: ReturnType<typeof useThreadDelete>["deleteThread"];
  localThreadId: string;
  prepareRun: ReturnType<typeof useMathReaderChatRuntime>["prepareRun"];
  projectId: string;
  runtime: AssistantRuntime;
}>;

function Probe({
  onSnapshot,
}: {
  onSnapshot: (value: RuntimeSnapshot) => void;
}) {
  const runtime = useAssistantRuntime();
  const actions = useSessionChatRuntimeDestructiveActions();
  const { prepareRun } = useMathReaderChatRuntime();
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
      prepareRun,
      projectId: activeProjectId,
      runtime,
    });
  }, [
    actions,
    activeProjectId,
    deleteThread,
    localThreadId,
    onSnapshot,
    prepareRun,
    runtime,
  ]);
  return null;
}

function ProjectKeyedProbe({
  onSnapshot,
}: {
  onSnapshot: (value: RuntimeSnapshot) => void;
}) {
  const { activeProjectId, apiUrl: scopeApiUrl } = useWorkspaceScope();
  return (
    <WorkspaceSelectionScope apiUrl={scopeApiUrl} projectId={activeProjectId}>
      <Probe onSnapshot={onSnapshot} />
    </WorkspaceSelectionScope>
  );
}

type RuntimeHarness = Readonly<{
  aborted: Set<string>;
  container: HTMLElement;
  events: string[];
  invalidatedQueryKeys: readonly unknown[][];
  postThreadIds: string[];
  streamRequests: Array<
    Readonly<{ bodyThreadId: unknown; pathThreadId: string }>
  >;
  putRequests: Array<Readonly<{ projectId: string; threadId: string }>>;
  navigationAttempts: string[];
  rejectNavigation: () => void;
  releaseInitialization: () => void;
  resolveNavigation: () => void;
  routeUpdates: URLSearchParams[];
  runtimeIdentities: AssistantRuntime[];
  selectRoute: (projectId: string, threadId?: string) => void;
  snapshot: () => RuntimeSnapshot;
  stream: (threadId: string) => ControlledStream;
  streams: Map<string, ControlledStream>;
}>;

function renderRuntimeHarness(
  t: TestContext,
  options: Readonly<{
    delayInitialization?: boolean;
    failInitialization?: boolean;
    gateNavigation?: boolean;
    initialProjectId: string;
    initialThreadId?: string;
    renderMessages?: boolean;
    streamError?: Readonly<{
      code: string;
      details: Record<string, unknown>;
      message: string;
    }>;
  }>,
): RuntimeHarness {
  const streams = new Map<string, ControlledStream>();
  const activeStreams = new Set<ControlledStream>();
  const aborted = new Set<string>();
  const deletedThreads = new Set<string>();
  const events: string[] = [];
  const invalidatedQueryKeys: unknown[][] = [];
  const navigationAttempts: string[] = [];
  const postThreadIds: string[] = [];
  const streamRequests: Array<
    Readonly<{ bodyThreadId: unknown; pathThreadId: string }>
  > = [];
  const putRequests: Array<Readonly<{ projectId: string; threadId: string }>> =
    [];
  const routeUpdates: URLSearchParams[] = [];
  const runtimeIdentities: AssistantRuntime[] = [];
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
  let latest: RuntimeSnapshot | undefined;
  let selectRoute: ((projectId: string, threadId?: string) => void) | undefined;
  let cleanupStarted = false;
  let rejectPendingNavigation: (() => void) | undefined;
  let resolvePendingNavigation: (() => void) | undefined;
  let initializationSettled = !options.delayInitialization;
  let resolveInitializationGate: (() => void) | undefined;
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
  const handleSnapshot = (snapshot: RuntimeSnapshot) => {
    latest = snapshot;
    runtimeIdentities.push(snapshot.runtime);
  };

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const projectThreadMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads\/([^/]+)$/,
    );
    const streamMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/stream$/,
    );
    const knownThread = threads.find((candidate) =>
      url.pathname.includes(candidate.id),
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
      const targetProjectId = url.pathname.split("/")[4];
      return Response.json(
        threads.filter(
          (candidate) =>
            candidate.project_id === targetProjectId &&
            !deletedThreads.has(candidate.id),
        ),
      );
    }
    if (request.method === "PUT" && projectThreadMatch) {
      const [, capturedProjectId, candidateRemoteId] = projectThreadMatch;
      putRequests.push({
        projectId: capturedProjectId,
        threadId: candidateRemoteId,
      });
      await initializationGate;
      if (cleanupStarted) {
        throw new DOMException("The test was cleaned up.", "AbortError");
      }
      events.push(`put:${candidateRemoteId}`);
      if (options.failInitialization) {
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
      return Response.json(threadFixture(candidateRemoteId, capturedProjectId));
    }
    if (request.method === "DELETE" && projectThreadMatch) {
      const threadId = projectThreadMatch[2];
      events.push(`delete:${threadId}`);
      deletedThreads.add(threadId);
      return new Response(null, { status: 204 });
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return Response.json([]);
    }
    if (request.method === "GET" && knownThread) {
      return Response.json(knownThread);
    }
    if (
      request.method === "GET" &&
      /^\/api\/v1\/chat\/threads\/[^/]+$/.test(url.pathname)
    ) {
      const remoteId = url.pathname.split("/").at(-1)!;
      const initialized = putRequests.find(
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
      events.push(`post:${threadId}`);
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
      const controlled = createControlledStream(
        threadId,
        request.signal,
        streams,
        activeStreams,
        () => {
          aborted.add(threadId);
          events.push(`abort:${threadId}`);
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
                ChatRuntimeProvider,
                null,
                createElement(
                  Fragment,
                  null,
                  createElement(ProjectKeyedProbe, {
                    onSnapshot: handleSnapshot,
                  }),
                  options.renderMessages
                    ? createElement(MessageList, {
                        assistantRendering: {
                          hideToolCalls: false,
                          hydrateCitationTarget: async (target) => target,
                          showReasoning: true,
                          statementCitationTargetsByDocument: {},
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

  t.after(() => {
    if (cleanupStarted) return;
    cleanupStarted = true;
    const cancelKnownRuns = () => {
      const runtime = latest?.runtime;
      if (!runtime) return;
      const state = runtime.threads.getState();
      const threadIds = new Set([
        state.mainThreadId,
        state.newThreadId,
        ...state.threadIds,
        ...state.archivedThreadIds,
      ]);
      for (const threadId of threadIds) {
        if (!threadId) continue;
        try {
          runtime.threads.getById(threadId).cancelRun();
        } catch {
          // A concurrent delete may remove a runtime between the state read and cancel.
        }
      }
    };
    const abortControlledStreams = () => {
      for (const stream of [...activeStreams]) stream.abort();
    };
    releaseInitialization();
    resolvePendingNavigation?.();
    abortControlledStreams();
    try {
      cancelKnownRuns();
      abortControlledStreams();
      view.unmount();
    } finally {
      useWorkspaceStateStore.setState({
        activeProjectId: previousWorkspaceState.activeProjectId,
        projects: previousWorkspaceState.projects,
      });
      queryClient.clear();
      activeStreams.clear();
      streams.clear();
      deletedThreads.clear();
      globalThis.fetch = originalFetch;
    }
  });
  const view = render(createElement(TestTree));

  return {
    aborted,
    container: view.container,
    events,
    invalidatedQueryKeys,
    navigationAttempts,
    postThreadIds,
    streamRequests,
    putRequests,
    rejectNavigation: () => {
      assert.ok(rejectPendingNavigation);
      const rejectNavigation = rejectPendingNavigation;
      rejectNavigation();
    },
    releaseInitialization,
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
    streams,
  };
}

async function waitForRemoteThread(
  harness: RuntimeHarness,
  threadId: string,
): Promise<RuntimeSnapshot> {
  await waitFor(() => {
    assert.equal(
      harness.snapshot().runtime.threads.mainItem.getState().remoteId,
      threadId,
    );
  }, boundedWait);
  return harness.snapshot();
}

async function waitForStream(
  harness: RuntimeHarness,
  threadId: string,
): Promise<void> {
  await waitFor(() => assert.ok(harness.streams.has(threadId)), boundedWait);
}

async function waitForRunning(
  runtime: AssistantRuntime,
  threadIds: readonly string[],
): Promise<void> {
  await waitFor(() => {
    for (const threadId of threadIds) {
      assert.equal(
        runtime.threads.getById(threadId).getState().isRunning,
        true,
      );
    }
  }, boundedWait);
}

async function waitForStopped(
  runtime: AssistantRuntime,
  threadIds: readonly string[],
): Promise<void> {
  await waitFor(() => {
    for (const threadId of threadIds) {
      assert.equal(
        runtime.threads.getById(threadId).getState().isRunning,
        false,
      );
    }
  }, boundedWait);
}

async function appendRun(
  runtime: AssistantRuntime,
  prompt: string,
): Promise<void> {
  await act(async () => {
    runtime.thread.append({
      role: "user",
      content: [{ type: "text", text: prompt }],
      runConfig,
    });
  });
}

async function selectHarnessRoute(
  harness: RuntimeHarness,
  projectId: string,
  threadId?: string,
): Promise<void> {
  await act(async () => {
    harness.selectRoute(projectId, threadId);
  });
}

test(
  "same-project A to B navigation retains two independently progressing streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const first = await waitForRemoteThread(harness, threadA);
    const sessionRuntime = first.runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      harness.stream(threadA).pushText("A retained");
      harness.stream(threadB).pushText("B complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A retained/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /B complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadB,
      );
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadB]);
    assert.ok(
      harness.runtimeIdentities.every((runtime) => runtime === sessionRuntime),
    );
  },
);

test(
  "cross-project A to C navigation retains concurrent streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadC,
      );
    }, boundedWait);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);

    await act(async () => {
      harness.stream(threadA).pushText("A across projects");
      harness.stream(threadC).pushText("C complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A across projects/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /C complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadC,
      );
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadC]);
    assert.ok(
      harness.runtimeIdentities.every((runtime) => runtime === sessionRuntime),
    );
  },
);

test(
  "thread deletion cancels its exact running target before delete and leaves the survivor live",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    const current = await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      await current.deleteThread({
        apiUrl,
        projectId: projectA,
        threadId: threadA,
      });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(
      sessionRuntime.threads.getById(threadB).getState().isRunning,
      true,
    );
    assert.deepEqual(harness.aborted, new Set([threadA]));
    assert.ok(harness.events.indexOf(`abort:${threadA}`) >= 0);
    assert.ok(
      harness.events.indexOf(`abort:${threadA}`) <
        harness.events.indexOf(`delete:${threadA}`),
    );

    await act(async () => {
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadB]);
  },
);

test(
  "project cancellation aborts only that project's runs and leaves another project live",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    const current = await waitForRemoteThread(harness, threadC);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);

    await act(async () => {
      current.actions.cancelProjectRuns({ apiUrl, projectId: projectA });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(
      sessionRuntime.threads.getById(threadC).getState().isRunning,
      true,
    );
    assert.deepEqual(harness.aborted, new Set([threadA]));

    await act(async () => {
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadC]);
  },
);

test(
  "delayed initialization auto-selects the canonical thread while its draft remains selected",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    initial.prepareRun(
      initial.localThreadId,
      undefined,
      "Delayed initialization",
      runConfig.custom.mathReader,
    );
    await appendRun(initial.runtime, "Initialize under A");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const initialization = harness.putRequests[0];
    assert.equal(initialization.projectId, projectA);

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectA);
      assert.equal(
        harness.snapshot().runtime.threads.mainItem.getState().remoteId,
        initialization.threadId,
      );
    }, boundedWait);

    assert.deepEqual(
      harness.routeUpdates.map((params) => ({
        projectId: params.get("projectId"),
        threadId: params.get("threadId"),
      })),
      [{ projectId: projectA, threadId: initialization.threadId }],
    );
    await waitFor(
      () => assert.deepEqual(harness.postThreadIds, [initialization.threadId]),
      boundedWait,
    );
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: initialization.threadId,
        pathThreadId: initialization.threadId,
      },
    ]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `put:${initialization.threadId}` ||
          event === `post:${initialization.threadId}` ||
          event === `navigate:${initialization.threadId}`,
      ),
      [
        `put:${initialization.threadId}`,
        `post:${initialization.threadId}`,
        `navigate:${initialization.threadId}`,
      ],
    );
    assert.doesNotMatch(initialization.threadId, /^__LOCALID_/);
    await act(async () => {
      harness.stream(initialization.threadId).finish();
    });
    await waitForStopped(initial.runtime, [initialization.threadId]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
  },
);

test(
  "a draft created after a project route change settles the owning project history",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);

    await selectHarnessRoute(harness, projectB);
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const draft = harness.snapshot();
    draft.prepareRun(
      draft.localThreadId,
      undefined,
      "Project B draft",
      runConfig.custom.mathReader,
    );
    await appendRun(draft.runtime, "Initialize under B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;
    assert.equal(harness.putRequests[0].projectId, projectB);
    await waitForStream(harness, canonicalThreadId);
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.runtime, [canonicalThreadId]);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys
          .slice(invalidationsBeforeFinish)
          .filter((key) => key[2] === "projects" && key[4] === "threads"),
        [["backend", apiUrl, "projects", projectB, "threads"]],
      );
    }, boundedWait);
  },
);

test(
  "selecting another same-project thread before initialization settles preserves the newer route",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    initial.prepareRun(
      initial.localThreadId,
      undefined,
      "Same-project delayed initialization",
      runConfig.custom.mathReader,
    );
    await appendRun(initial.runtime, "Initialize A before selecting B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;

    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    assert.equal(harness.snapshot().projectId, projectA);
    assert.equal(initial.runtime.threads.mainItem.getState().remoteId, threadB);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.deepEqual(harness.routeUpdates, []);
    assert.equal(
      initial.runtime.threads.getById(canonicalThreadId).getState().isRunning,
      true,
    );
    assert.equal(harness.aborted.has(canonicalThreadId), false);

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.runtime, [canonicalThreadId]);
  },
);

test(
  "cross-project navigation keeps delayed A offscreen while C streams independently",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    initial.prepareRun(
      initial.localThreadId,
      undefined,
      "Cross-project delayed initialization",
      runConfig.custom.mathReader,
    );
    await appendRun(initial.runtime, "Initialize A before selecting C");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;

    await selectHarnessRoute(harness, projectB, threadC);
    await waitForRemoteThread(harness, threadC);
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);
    await appendRun(initial.runtime, "Run C while A remains live");
    await waitForStream(harness, threadC);
    await waitForRunning(initial.runtime, [canonicalThreadId, threadC]);

    await act(async () => {
      harness.stream(canonicalThreadId).pushText("A retained offscreen");
      harness.stream(threadC).pushText("C progressed independently");
    });
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(
        initial.runtime.threads.mainItem.getState().remoteId,
        threadC,
      );
      assert.match(
        selectedMessageText(initial.runtime),
        /C progressed independently/,
      );
      assert.doesNotMatch(
        selectedMessageText(initial.runtime),
        /A retained offscreen/,
      );
    }, boundedWait);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.aborted.has(canonicalThreadId), false);

    await selectHarnessRoute(harness, projectA, canonicalThreadId);
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectA);
      assert.equal(
        initial.runtime.threads.mainItem.getState().remoteId,
        canonicalThreadId,
      );
      assert.match(
        selectedMessageText(initial.runtime),
        /A retained offscreen/,
      );
      assert.doesNotMatch(
        selectedMessageText(initial.runtime),
        /C progressed independently/,
      );
    }, boundedWait);

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
      harness.stream(threadC).finish();
    });
    await waitForStopped(initial.runtime, [canonicalThreadId, threadC]);
  },
);

test(
  "initialization failure after navigation cannot steal the newer route",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      failInitialization: true,
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    initial.prepareRun(
      initial.localThreadId,
      undefined,
      "Failed delayed initialization",
      runConfig.custom.mathReader,
    );
    let initializationResult!: Promise<unknown>;
    await act(async () => {
      initializationResult = initial.runtime.threads.mainItem.initialize().then(
        () => undefined,
        (error: unknown) => error,
      );
      await Promise.resolve();
    });
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );

    await selectHarnessRoute(harness, projectB, threadC);
    await waitForRemoteThread(harness, threadC);
    await act(async () => {
      harness.releaseInitialization();
    });
    const initializationError = await initializationResult;
    assert.match(String(initializationError), /Failed to ensure thread/);

    assert.equal(harness.snapshot().projectId, projectB);
    assert.equal(initial.runtime.threads.mainItem.getState().remoteId, threadC);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.deepEqual(harness.routeUpdates, []);
    assert.deepEqual(harness.postThreadIds, []);
  },
);

test(
  "navigation rejection cannot block active-draft initialization or leak an unhandled rejection",
  { timeout: 5_000 },
  async (t) => {
    const originalConsoleError = console.error;
    const reportedNavigationErrors: unknown[][] = [];
    console.error = (...args: unknown[]) => {
      reportedNavigationErrors.push(args);
    };
    t.after(() => {
      console.error = originalConsoleError;
    });

    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      gateNavigation: true,
      initialProjectId: projectA,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    initial.prepareRun(
      initial.localThreadId,
      undefined,
      "Rejected navigation",
      runConfig.custom.mathReader,
    );

    await appendRun(initial.runtime, "Initialize despite rejected navigation");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(harness.routeUpdates, []);
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: canonicalThreadId,
        pathThreadId: canonicalThreadId,
      },
    ]);
    assert.doesNotMatch(canonicalThreadId, /^__LOCALID_/);
    assert.equal(harness.snapshot().projectId, projectA);

    await act(async () => {
      harness.rejectNavigation();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(reportedNavigationErrors.length, 1);
      assert.equal(
        reportedNavigationErrors[0][0],
        "Failed to navigate to initialized chat thread",
      );
    }, boundedWait);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `put:${canonicalThreadId}` ||
          event === `post:${canonicalThreadId}` ||
          event === `navigate:${canonicalThreadId}`,
      ),
      [
        `put:${canonicalThreadId}`,
        `post:${canonicalThreadId}`,
        `navigate:${canonicalThreadId}`,
      ],
    );

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.runtime, [canonicalThreadId]);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
  },
);

for (const failure of [
  {
    code: "stale_edit_target",
    message: "That edit target is stale. Refresh and try again.",
  },
  {
    code: "stale_regeneration_target",
    message: "That regeneration target is stale. Refresh and try again.",
  },
  {
    code: "checkpoint_unavailable",
    message: "That checkpoint is no longer available.",
  },
] as const) {
  test(
    `pre-stream ${failure.code} renders once without an external message binding`,
    { timeout: 5_000 },
    async (t) => {
      const harness = renderRuntimeHarness(t, {
        initialProjectId: projectA,
        initialThreadId: threadA,
        renderMessages: true,
        streamError: {
          ...failure,
          details: {
            canonical_checkpoint: { secret: "checkpoint-secret" },
            prompt: "private prompt",
            provider: "private-provider",
            stack: "private stack",
          },
        },
      });
      const runtime = (await waitForRemoteThread(harness, threadA)).runtime;

      await appendRun(runtime, `Trigger ${failure.code}`);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, `${failure.message}Retry`);
      }, boundedWait);
      await waitForStopped(runtime, [threadA]);
      await waitFor(() => {
        assert.equal(
          harness.container.querySelectorAll('[role="alert"]').length,
          1,
        );
      }, boundedWait);
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /checkpoint-secret/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private prompt/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private-provider/,
      );
      assert.doesNotMatch(harness.container.textContent ?? "", /private stack/);

      await selectHarnessRoute(harness, projectA, threadB);
      await waitForRemoteThread(harness, threadB);
      assert.equal(
        harness.container.querySelectorAll('[role="alert"]').length,
        0,
      );
      await selectHarnessRoute(harness, projectA, threadA);
      await waitForRemoteThread(harness, threadA);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, `${failure.message}Retry`);
      }, boundedWait);
    },
  );
}
