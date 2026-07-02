import { type TestContext } from "node:test";
import {
  createElement,
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { flushSync } from "react-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import {
  PdfCurrentContext,
  type PdfCurrentContextValue,
} from "@/sections/pdf-viewer/pdf-current-context";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useProjectWorkspaceSync } from "@/hooks/use-project-workspace-sync";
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

export type VisibleThreadControls = {
  showThread: (threadId: string | null) => void;
};

type ThreadSelectionDelay = (
  nextThreadId: string | null,
) => Promise<void> | void;

type ThreadSelectionOptions = {
  beforeCommit?: () => void;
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
  const {
    activeProjectId,
    apiUrl,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const projectActions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });

  useEffect(() => {
    onControls({
      setProjectId: (projectId) => {
        void projectActions.selectProject(projectId);
      },
    });
  }, [onControls, projectActions.selectProject]);

  return null;
}

function RouteProbe({
  onControls,
}: {
  onControls: (controls: RouteControls) => void;
}) {
  const [, setApiUrl] = useQueryState("apiUrl");
  const { setThreadId } = useWorkspaceRouteState();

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
  const { activeProjectId, apiUrl } = useActiveProject();
  const { setThreadId, threadId } = useWorkspaceRouteState();
  const chatActions = useChatActions({
    apiUrl,
    projectId: activeProjectId,
    setThreadId,
    threadId,
  });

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
  currentPdfContext = currentPdfContextValue,
  initialSearchParams,
  onUrlUpdate = () => {},
  pdfHighlights = pdfHighlightContextValue,
  queryClient,
}: {
  children?: ReactNode;
  currentPdfContext?: PdfCurrentContextValue;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfHighlights?: PdfViewerHighlightContextValue;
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
              value: currentPdfContext,
            },
            createElement(
              PdfViewerHighlightContext.Provider,
              {
                value: pdfHighlights,
              },
              children,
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

export function renderChatActionsWithVisibleThread({
  onControls,
  onRestoreSubmittedText = () => {},
  onSnapshot = () => {},
  onVisibleThreadControls = () => {},
  onVisibleThreadId = () => {},
  queryClient,
  rejectThreadSelection,
  waitBeforeSelection,
  waitBeforeSelectionSettles,
}: {
  onControls: (controls: RuntimeControls) => void;
  onRestoreSubmittedText?: (text: string) => void;
  onSnapshot?: (snapshot: RuntimeSnapshot) => void;
  onVisibleThreadControls?: (controls: VisibleThreadControls) => void;
  onVisibleThreadId?: (threadId: string | null) => void;
  queryClient: QueryClient;
  rejectThreadSelection?: Error;
  waitBeforeSelection?: ThreadSelectionDelay;
  waitBeforeSelectionSettles?: ThreadSelectionDelay;
}) {
  function Harness() {
    const [threadId, setThreadIdState] = useState<string | null>(null);
    const threadIdRef = useRef<string | null>(threadId);
    const pendingSelectionSettleRef = useRef<{
      resolve: () => void;
      threadId: string | null;
    } | null>(null);
    threadIdRef.current = threadId;

    useEffect(() => {
      onVisibleThreadId(threadId);
      const pendingSelection = pendingSelectionSettleRef.current;
      if (!pendingSelection || pendingSelection.threadId !== threadId) {
        return;
      }
      pendingSelectionSettleRef.current = null;
      void Promise.resolve(waitBeforeSelectionSettles?.(threadId)).then(
        pendingSelection.resolve,
      );
    }, [onVisibleThreadId, threadId, waitBeforeSelectionSettles]);

    const setThreadId = useCallback(
      async (
        nextThreadId: string | null,
        options?: ThreadSelectionOptions,
      ) => {
        if (rejectThreadSelection) {
          throw rejectThreadSelection;
        }
        await waitBeforeSelection?.(nextThreadId);
        options?.beforeCommit?.();
        if (threadIdRef.current !== nextThreadId) {
          await new Promise<void>((resolve) => {
            pendingSelectionSettleRef.current = {
              resolve,
              threadId: nextThreadId,
            };
            flushSync(() => {
              setThreadIdState(nextThreadId);
            });
          });
        }
        return true;
      },
      [rejectThreadSelection, waitBeforeSelection],
    );

    const chatActions = useChatActions({
      apiUrl,
      onRestoreSubmittedText,
      projectId: "project-1",
      setThreadId,
      threadId,
    });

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
      onVisibleThreadControls({
        showThread: (nextThreadId) => {
          void setThreadId(nextThreadId);
        },
      });
    }, [onVisibleThreadControls, setThreadId]);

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

  return render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );
}

export function renderRuntime({
  currentPdfContext = currentPdfContextValue,
  initialData,
  initialSearchParams,
  onRuntimeControls,
  onRuntimeSnapshot,
  onProjectControls = () => {},
  onRouteControls = () => {},
  onUrlUpdate = () => {},
  pdfHighlights = pdfHighlightContextValue,
  queryClient,
}: {
  currentPdfContext?: PdfCurrentContextValue;
  initialData: InitialWorkspaceData;
  initialSearchParams: string;
  onRuntimeControls: (controls: RuntimeControls) => void;
  onRuntimeSnapshot?: (snapshot: RuntimeSnapshot) => void;
  onProjectControls?: (controls: ProjectControls) => void;
  onRouteControls?: (controls: RouteControls) => void;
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
        onUrlUpdate,
        pdfHighlights,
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
