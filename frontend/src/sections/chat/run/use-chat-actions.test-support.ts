import type { TestContext } from "node:test";
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";
import {
  createElement,
  useEffect,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import type { ChatRunContext } from "@/lib/chat/scope";
import type { ChatThread, Message } from "@/lib/chat/types";
import { projectThreadsFromCachedQueryData } from "@/lib/chat/threads/list-cache";
import { queryKeys } from "@/lib/query-keys";
import type { ChatSubmissionTarget } from "@/lib/workspace/visible-scope";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";
import {
  useWorkspaceScope,
  WorkspaceScopeProvider,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useChatActions, type ChatActions } from "./use-chat-actions";

export const apiUrl = "http://api.test";
export const threadId = "thread-1";
export const now = "2026-07-13T12:00:00.000Z";

type NuqsProps = Omit<ComponentProps<typeof NuqsTestingAdapter>, "children"> & {
  children?: ReactNode;
};
const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsProps>;

export const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  selections: [],
};

export function workspaceCapture(
  capturedThreadId: string | null = threadId,
  projectId = "project-1",
) {
  return {
    scope: { apiUrl, projectId, threadId: capturedThreadId },
    payload: {
      activeDocumentId: "document-1",
      openDocumentIds: ["document-1", "document-2"],
      pageByDocumentId: { "document-1": 4, "document-2": 9 },
    },
  };
}

export function existingSubmissionTarget(
  capturedThreadId: string = threadId,
  projectId = "project-1",
): ChatSubmissionTarget {
  return {
    kind: "existing-thread",
    scope: { apiUrl, projectId, threadId: capturedThreadId },
  };
}

export function newSubmissionTarget(
  newThreadId: string,
  projectId = "project-1",
): ChatSubmissionTarget {
  return {
    kind: "new-thread",
    newThreadId,
    sourceScope: { apiUrl, projectId, threadId: null },
  };
}

export function cachedProjectThread(
  queryClient: QueryClient,
  projectId: string,
  expectedThreadId: string,
): ChatThread | undefined {
  for (const [, data] of queryClient.getQueriesData({
    queryKey: queryKeys.projectThreadsRoot(apiUrl, projectId),
  })) {
    const thread = projectThreadsFromCachedQueryData(data).find(
      (candidate) => candidate.id === expectedThreadId,
    );
    if (thread) return thread;
  }
  return undefined;
}

export type InvalidationFilters = Parameters<
  QueryClient["invalidateQueries"]
>[0];

export function recordQueryInvalidations(
  testContext: TestContext,
  queryClient: QueryClient,
): InvalidationFilters[] {
  const invalidations: InvalidationFilters[] = [];
  const invalidateQueries = queryClient.invalidateQueries.bind(queryClient);
  testContext.mock.method(
    queryClient,
    "invalidateQueries",
    (filters: InvalidationFilters) => {
      invalidations.push(filters);
      return invalidateQueries(filters);
    },
  );
  return invalidations;
}

export function invalidationForQueryKey(
  invalidations: InvalidationFilters[],
  queryKey: readonly unknown[],
): InvalidationFilters | undefined {
  return invalidations.find((filters) =>
    isDeepStrictEqual(filters?.queryKey, queryKey),
  );
}

export function contextWithSelection(documentId: string): ChatRunContext {
  return {
    ...context,
    selections: [
      {
        document_id: documentId,
        pages: [{ page_index: 0, rects: [] }],
        sentence_indices: null,
        source_offsets: null,
        text: "Selected text",
      },
    ],
  };
}

export function human(id: string, text: string): Message {
  return { id, role: "user", parts: [{ type: "text", text }] };
}

export function assistant(id: string, text: string): Message {
  return {
    id,
    role: "assistant",
    parts: [{ type: "text", text, state: "done" }],
  };
}

export function threadFixture(
  id: string = threadId,
  projectId: string = "project-1",
): ChatThread {
  return {
    created_at: now,
    id,
    preview: "Question",
    project_id: projectId,
    title: "Question",
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

export function liveEventStream(initialStatus: Record<string, unknown>) {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(nextController) {
        controller = nextController;
        nextController.enqueue(
          encoder.encode(
            `data: ${JSON.stringify({
              type: "thread.run.status",
              ...initialStatus,
            })}\n\n`,
          ),
        );
      },
    }),
    { headers: { "content-type": "text/event-stream" } },
  );
  return {
    emit(type: string, payload: Record<string, unknown>) {
      controller.enqueue(
        encoder.encode(`data: ${JSON.stringify({ type, ...payload })}\n\n`),
      );
    },
    response,
  };
}

export function runEvent(
  status: "cancelled" | "failed" | "idle" | "running",
  overrides: Record<string, unknown> = {},
) {
  return {
    activeRunId: status === "running" ? "run-1" : null,
    activity: status === "running" ? "running" : "idle",
    error: null,
    regeneration: {
      availability: status === "running" ? "unavailable" : "ineligible",
    },
    runId: "run-1",
    threadId,
    ...overrides,
  };
}

export function createHarness(
  initialMessages: Message[],
  initialThreadId: string | null = threadId,
) {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { retry: false },
      queries: { retry: false, staleTime: Infinity },
    },
  });
  const thread = threadFixture();
  installWorkspaceQueryFixture(queryClient, {
    activeProjectId: "project-1",
    apiUrl,
    projectDocuments: [],
    projects: [
      { id: "project-1", name: "Project 1" },
      { id: "project-2", name: "Project 2" },
    ],
    threads: [thread],
  });
  if (initialThreadId) {
    queryClient.setQueryData(
      queryKeys.chatThread(apiUrl, initialThreadId),
      thread,
    );
    queryClient.setQueryData(
      queryKeys.threadMessages(apiUrl, initialThreadId),
      initialMessages,
    );
  }
  const latest: { current: ChatActions | null } = { current: null };
  const searchParams = new URLSearchParams({
    apiUrl,
    projectId: "project-1",
  });
  if (initialThreadId) searchParams.set("threadId", initialThreadId);
  let replaceParams: ((params: URLSearchParams) => void) | null = null;
  let currentParams = searchParams;

  function Probe() {
    const scope = useWorkspaceScope();
    const actions = useChatActions({
      apiUrl: scope.apiUrl,
      projectId: scope.activeProjectId,
      threadId: scope.threadId ?? null,
    });
    useEffect(() => {
      latest.current = actions;
    }, [actions]);
    return null;
  }

  function Harness() {
    const [params, setParams] = useState(searchParams);
    replaceParams = setParams;
    currentParams = params;
    return createElement(
      OptionalChildrenNuqsTestingAdapter,
      {
        hasMemory: true,
        searchParams: params,
        onUrlUpdate: (event) =>
          setParams(new URLSearchParams(event.searchParams)),
      },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: params },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(
              WorkspaceNavigationProvider,
              null,
              createElement(Probe),
            ),
          ),
        ),
      ),
    );
  }

  const view = render(createElement(Harness));
  return {
    get actions() {
      assert.ok(latest.current);
      return latest.current;
    },
    queryClient,
    get searchParams() {
      return currentParams;
    },
    replaceRoute(params: URLSearchParams) {
      const replace = replaceParams;
      assert.ok(replace);
      act(() => replace(params));
    },
    unmount: view.unmount,
  };
}
