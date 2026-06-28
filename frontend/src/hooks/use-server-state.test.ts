import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import { useProjectThreads, useThreadMessages } from "./use-server-state";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function QueryHarness({ children }: { children: ReactNode }) {
  const queryClient = createTestQueryClient();

  return createElement(QueryClientProvider, {
    children,
    client: queryClient,
  });
}

function ProjectThreadsProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectThreads(apiUrl, projectId);
  return null;
}

function ThreadMessagesProbe({
  apiUrl,
  threadId,
}: {
  apiUrl: string;
  threadId: string;
}) {
  useThreadMessages(apiUrl, threadId);
  return null;
}

test("useProjectThreads is disabled without apiUrl or projectId", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return Response.json([]);
  };

  render(
    createElement(QueryHarness, {
      children: createElement(
        TestFragment,
        null,
        createElement(ProjectThreadsProbe, {
          apiUrl: "",
          projectId: "project-1",
        }),
        createElement(ProjectThreadsProbe, {
          apiUrl: "http://api.test",
          projectId: "",
        }),
      ),
    }),
  );

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(fetchCalls, 0);
});

test("thread query hooks pass TanStack Query cancellation signals to fetch", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestSignals: AbortSignal[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requestSignals.push(request.signal);
    return new Promise<Response>(() => {});
  };

  const view = render(
    createElement(QueryHarness, {
      children: createElement(
        TestFragment,
        null,
        createElement(ProjectThreadsProbe, {
          apiUrl: "http://api.test",
          projectId: "project-1",
        }),
        createElement(ThreadMessagesProbe, {
          apiUrl: "http://api.test",
          threadId: "thread-1",
        }),
      ),
    }),
  );

  await waitFor(() => {
    assert.equal(requestSignals.length, 2);
    assert.equal(requestSignals.every((signal) => signal.aborted), false);
  });

  view.unmount();

  await waitFor(() => {
    assert.equal(requestSignals.every((signal) => signal.aborted), true);
  });
});

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}
