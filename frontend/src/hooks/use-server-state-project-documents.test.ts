import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import { activeProjectDocumentIds } from "@/lib/workspace/project-document-cache";
import { projectDocumentsQueryOptions } from "@/lib/workspace/query-options";

import {
  createTestQueryClient,
  ProjectDocumentsPaginationProbe,
  type ProjectDocumentsSnapshot,
  ProjectDocumentStatusPollingProbe,
  QueryHarness,
  summaryFixture,
} from "@/test/use-server-state-harness";

test("refreshing the first document page preserves a loaded continuation tail", async (t) => {
  const originalFetch = globalThis.fetch;
  const first = summaryFixture("document-1");
  const tail = summaryFixture("document-tail");
  const refreshed = { ...first, title: "Refreshed" };
  let requestCount = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(request.method, "GET");
    assert.equal(
      new URL(request.url).pathname,
      "/api/v1/projects/project-1/documents",
    );
    requestCount += 1;
    return Response.json({
      items: requestCount === 1 ? [first] : [refreshed],
      next_cursor: "document-1",
    });
  };
  const queryClient = createTestQueryClient();
  const options = projectDocumentsQueryOptions("http://api.test", "project-1");
  await queryClient.fetchQuery(options);
  queryClient.setQueryData(options.queryKey, [first, tail]);
  queryClient.setQueryData(
    queryKeys.projectDocumentHydrationIds("http://api.test", "project-1"),
    [first.id, tail.id],
  );
  await queryClient.fetchQuery({ ...options, staleTime: 0 });
  assert.deepEqual(queryClient.getQueryData(options.queryKey), [
    refreshed,
    tail,
  ]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocumentHydrationIds("http://api.test", "project-1"),
    ),
    [tail.id],
  );
  queryClient.clear();
});

test("load more preserves its cursor across failure and advances after retry", async (t) => {
  const originalFetch = globalThis.fetch;
  const first = summaryFixture("document-1");
  const second = summaryFixture("document-2");
  const cursors: Array<string | null> = [];
  let continuationAttempts = 0;
  let snapshot: ProjectDocumentsSnapshot | undefined;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    assert.equal(request.method, "GET");
    assert.equal(url.pathname, "/api/v1/projects/project-1/documents");
    const cursor = url.searchParams.get("cursor");
    cursors.push(cursor);
    if (!cursor) {
      return Response.json({ items: [first], next_cursor: first.id });
    }
    continuationAttempts += 1;
    if (continuationAttempts === 1) {
      return Response.json({ detail: "temporary failure" }, { status: 503 });
    }
    return Response.json({ items: [second], next_cursor: null });
  };
  const queryClient = createTestQueryClient();
  const onSnapshot = (nextSnapshot: ProjectDocumentsSnapshot) => {
    snapshot = nextSnapshot;
  };
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentsPaginationProbe, {
        apiUrl: "http://api.test",
        onSnapshot,
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => assert.equal(snapshot?.hasMore, true));
  await act(async () => {
    await snapshot?.loadMore();
  });
  await waitFor(() => assert.ok(snapshot?.loadMoreError));
  assert.equal(snapshot?.hasMore, true);
  await act(async () => {
    await snapshot?.loadMore();
  });
  await waitFor(() => assert.equal(snapshot?.hasMore, false));
  assert.equal(snapshot?.loadMoreError, null);
  assert.deepEqual(
    snapshot?.data?.map((document) => document.id),
    [first.id, second.id],
  );
  assert.deepEqual(cursors, [null, first.id, first.id]);
  view.unmount();
  queryClient.clear();
});

const paginationScopeChanges = [
  {
    label: "project ID change",
    next: { apiUrl: "http://old-api.test", projectId: "project-b" },
    old: { apiUrl: "http://old-api.test", projectId: "project-a" },
  },
  {
    label: "API URL change",
    next: { apiUrl: "http://new-api.test", projectId: "project-a" },
    old: { apiUrl: "http://old-api.test", projectId: "project-a" },
  },
] as const;

for (const { label, next, old } of paginationScopeChanges) {
  for (const staleOutcome of ["success", "error"] as const) {
    test(`a stale load-more ${staleOutcome} cannot alter the snapshot after ${label}`, async (t) => {
      const originalFetch = globalThis.fetch;
      const oldFirst = summaryFixture("old-scope-first");
      const oldTail = summaryFixture("old-scope-tail");
      const nextFirst = summaryFixture("next-scope-first");
      let resolveContinuation!: (response: Response) => void;
      const continuation = new Promise<Response>((resolve) => {
        resolveContinuation = resolve;
      });
      let continuationStarted = false;
      let snapshot: ProjectDocumentsSnapshot | undefined;
      t.after(() => {
        globalThis.fetch = originalFetch;
      });
      globalThis.fetch = async (input, init) => {
        const request =
          input instanceof Request ? input : new Request(input, init);
        const url = new URL(request.url);
        if (request.method !== "GET") {
          throw new Error(`Unexpected ${request.method} request to ${url}`);
        }
        const oldPath = `/api/v1/projects/${old.projectId}/documents`;
        const nextPath = `/api/v1/projects/${next.projectId}/documents`;
        if (url.origin === old.apiUrl && url.pathname === oldPath) {
          const cursor = url.searchParams.get("cursor");
          if (cursor) {
            assert.equal(cursor, oldFirst.id);
            continuationStarted = true;
            return continuation;
          }
          return Response.json({
            items: [oldFirst],
            next_cursor: oldFirst.id,
          });
        }
        if (url.origin === next.apiUrl && url.pathname === nextPath) {
          assert.equal(url.searchParams.get("cursor"), null);
          return Response.json({ items: [nextFirst], next_cursor: null });
        }
        throw new Error(`Unexpected GET request to ${url}`);
      };

      const queryClient = createTestQueryClient();
      const onSnapshot = (nextSnapshot: ProjectDocumentsSnapshot) => {
        snapshot = nextSnapshot;
      };
      const renderProbe = (scope: { apiUrl: string; projectId: string }) =>
        createElement(
          QueryHarness,
          { queryClient },
          createElement(ProjectDocumentsPaginationProbe, {
            apiUrl: scope.apiUrl,
            onSnapshot,
            projectId: scope.projectId,
          }),
        );
      const view = render(renderProbe(old));
      await waitFor(() => assert.equal(snapshot?.hasMore, true));

      let loadMorePromise!: Promise<void>;
      act(() => {
        loadMorePromise = snapshot!.loadMore();
      });
      await waitFor(() => assert.equal(continuationStarted, true));
      act(() => view.rerender(renderProbe(next)));
      await waitFor(() => {
        assert.deepEqual(
          snapshot?.data?.map((document) => document.id),
          [nextFirst.id],
        );
        assert.equal(snapshot?.hasMore, false);
        assert.equal(snapshot?.isFetchingMore, false);
        assert.equal(snapshot?.loadMoreError, null);
      });

      await act(async () => {
        resolveContinuation(
          staleOutcome === "success"
            ? Response.json({ items: [oldTail], next_cursor: null })
            : Response.json({ detail: "late failure" }, { status: 503 }),
        );
        await loadMorePromise;
      });
      assert.deepEqual(
        snapshot?.data?.map((document) => document.id),
        [nextFirst.id],
      );
      assert.equal(snapshot?.hasMore, false);
      assert.equal(snapshot?.loadMoreError, null);
      assert.equal(snapshot?.isFetchingMore, false);
      view.unmount();
      queryClient.clear();
    });
  }
}

test("the polling owner sends one status request with at most 100 active IDs", async (t) => {
  const originalFetch = globalThis.fetch;
  const activeDocuments = Array.from({ length: 102 }, (_, index) =>
    summaryFixture(`document-${index}`, "statements_pending"),
  );
  const statusBodies: unknown[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/documents/status"
    ) {
      statusBodies.push(await request.json());
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      return Response.json({ items: activeDocuments, next_cursor: null });
    }
    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };
  const queryClient = createTestQueryClient();
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentStatusPollingProbe, {
        apiUrl: "http://api.test",
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => assert.equal(statusBodies.length, 1));
  assert.deepEqual(statusBodies[0], {
    document_ids: activeDocuments.slice(0, 100).map((document) => document.id),
  });
  view.unmount();
  queryClient.clear();
});

test("status polling patches completion into the canonical cache and stops observing the ID", async (t) => {
  const originalFetch = globalThis.fetch;
  const activeDocument = summaryFixture(
    "document-active",
    "statements_pending",
  );
  let statusRequests = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/documents/status"
    ) {
      statusRequests += 1;
      return Response.json([
        {
          id: activeDocument.id,
          processing_status: {
            completed: 0,
            failure: null,
            phase: "ready",
            total: null,
          },
        },
      ]);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      return Response.json({ items: [activeDocument], next_cursor: null });
    }
    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };
  const queryClient = createTestQueryClient();
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentStatusPollingProbe, {
        apiUrl: "http://api.test",
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => {
    const cached = queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments("http://api.test", "project-1"),
    );
    assert.ok(cached);
    assert.equal(cached[0].processing_status.phase, "ready");
    assert.deepEqual(activeProjectDocumentIds(cached), []);
  });
  assert.equal(statusRequests, 1);
  view.unmount();
  queryClient.clear();
});
