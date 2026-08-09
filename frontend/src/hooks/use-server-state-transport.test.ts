import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";

import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

import {
  ChatThreadProbe,
  createTestQueryClient,
  ProjectDocumentsProbe,
  ProjectThreadsInfiniteProbe,
  ProjectsProbe,
  QueryHarness,
  TestFragment,
  ThreadMessagesProbe,
} from "@/test/use-server-state-harness";

test("thread query hooks pass TanStack Query cancellation signals to fetch", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return new Promise<Response>(() => {});
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(
        TestFragment,
        null,
        createElement(ProjectThreadsInfiniteProbe, {
          apiUrl: "http://api.test",
          onSnapshot: () => undefined,
          profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
          projectId: "project-1",
        }),
        createElement(ThreadMessagesProbe, {
          apiUrl: "http://api.test",
          threadId: "thread-1",
        }),
        createElement(ChatThreadProbe, {
          apiUrl: "http://api.test",
          onThread: () => undefined,
          threadId: "thread-1",
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.equal(requests.length, 3);
    assert.equal(
      requests.every((request) => request.signal.aborted),
      false,
    );
  });

  view.unmount();

  await waitFor(() => {
    assert.deepEqual(
      requests.map((request) => ({
        aborted: request.signal.aborted,
        pathname: new URL(request.url).pathname,
      })),
      requests.map((request) => ({
        aborted: true,
        pathname: new URL(request.url).pathname,
      })),
    );
  });
});

test("shared workspace factories and hooks use browser defaults and cancellation signals", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return new Promise<Response>(() => {});
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(
        TestFragment,
        null,
        createElement(ProjectsProbe, { apiUrl: "http://api.test" }),
        createElement(ProjectDocumentsProbe, {
          apiUrl: "http://api.test",
          projectId: "project-1",
        }),
        createElement(ProjectThreadsInfiniteProbe, {
          apiUrl: "http://api.test",
          onSnapshot: () => undefined,
          profile: SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
          projectId: "project-1",
        }),
      ),
    ),
  );

  await waitFor(() => assert.equal(requests.length, 3));
  assert.deepEqual(
    requests.map((request) => request.cache),
    ["default", "default", "default"],
  );
  assert.equal(
    requests.every((request) => !request.signal.aborted),
    true,
  );

  view.unmount();

  await waitFor(() =>
    assert.equal(
      requests.every((request) => request.signal.aborted),
      true,
    ),
  );
});

test("shared workspace factories apply server cache mode and bound the first document page", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requests.push(request);
    if (request.method !== "GET") {
      throw new Error(`Unexpected ${request.method} request to ${url}`);
    }
    if (url.pathname === "/api/v1/projects") {
      return Response.json([]);
    }
    if (url.pathname === "/api/v1/projects/project-1/documents") {
      return Response.json({ items: [], next_cursor: null });
    }
    if (url.pathname === "/api/v1/projects/project-1/chat/threads") {
      return Response.json([]);
    }
    throw new Error(`Unexpected GET request to ${url}`);
  };

  const queryClient = createTestQueryClient();
  await queryClient.prefetchQuery(
    projectsQueryOptions("http://api.test", { cache: "no-store" }),
  );
  await queryClient.prefetchQuery(
    projectDocumentsQueryOptions("http://api.test", "project-1", {
      cache: "no-store",
    }),
  );
  await queryClient.prefetchInfiniteQuery(
    projectThreadsInfiniteQueryOptions(
      "http://api.test",
      "project-1",
      SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
      { cache: "no-store" },
    ),
  );

  assert.deepEqual(
    requests.map((request) => request.cache),
    ["no-store", "no-store", "no-store"],
  );
  const documentRequest = requests.find((request) =>
    request.url.includes("/documents"),
  );
  assert.ok(documentRequest);
  assert.equal(new URL(documentRequest.url).searchParams.get("limit"), "50");
  assert.equal(
    projectDocumentsQueryOptions("http://api.test", "project-1")
      .refetchInterval,
    undefined,
  );
  queryClient.clear();
});
