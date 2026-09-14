import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";

import { queryKeys } from "@/lib/query-keys";
import {
  useProjectArtifact,
  useProjectArtifacts,
} from "./use-project-artifacts";

function artifact(id: string, projectId = "project-a") {
  return {
    id,
    project_id: projectId,
    filename: `${id}.md`,
    title: id,
    created_at: "2026-09-11T12:00:00Z",
    updated_at: "2026-09-11T12:00:00Z",
  };
}

test("artifact paging preserves visible rows and cursor on failure, then retries the same page", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity } },
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });
  const cursors: Array<string | null> = [];
  let continuationAttempts = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    assert.equal(url.pathname, "/api/v1/projects/project-a/artifacts");
    assert.equal(url.searchParams.get("limit"), "20");
    const cursor = url.searchParams.get("cursor");
    cursors.push(cursor);
    if (!cursor)
      return Response.json({
        items: [artifact("first")],
        next_cursor: "first",
      });
    continuationAttempts++;
    if (continuationAttempts === 1)
      return Response.json({ detail: "temporary failure" }, { status: 503 });
    return Response.json({ items: [artifact("second")], next_cursor: null });
  };
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const hook = renderHook(
    () => useProjectArtifacts("http://api.test", "project-a"),
    { wrapper },
  );
  await waitFor(() => assert.equal(hook.result.current.artifacts.length, 1));
  await act(async () => {
    await hook.result.current.loadMore();
  });
  await waitFor(() =>
    assert.equal(hook.result.current.isFetchNextPageError, true),
  );
  assert.deepEqual(
    hook.result.current.artifacts.map((item) => item.id),
    ["first"],
  );
  assert.equal(hook.result.current.hasNextPage, true);
  await act(async () => {
    await hook.result.current.loadMore();
  });
  await waitFor(() => assert.equal(hook.result.current.hasNextPage, false));
  assert.deepEqual(
    hook.result.current.artifacts.map((item) => item.id),
    ["first", "second"],
  );
  assert.deepEqual(cursors, [null, "first", "first"]);
  hook.unmount();
});

test("a deleted artifact clears cached source content without a query error", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity } },
  });
  queryClient.setQueryData(queryKeys.projectArtifact("project-a", "deleted"), {
    ...artifact("deleted"),
    content: "Previously rendered source",
    citation_parts: [],
  });
  globalThis.fetch = async () =>
    Response.json(
      {
        error: {
          code: "project_artifact_not_found",
          message: "Project artifact not found.",
          request_id: "test",
        },
      },
      { status: 404 },
    );
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const hook = renderHook(
    () => useProjectArtifact("http://api.test", "project-a", "deleted"),
    { wrapper },
  );
  t.after(() => {
    hook.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  });
  await waitFor(() => assert.equal(hook.result.current.data, null));
  assert.equal(hook.result.current.isError, false);
  assert.equal(hook.result.current.isSuccess, true);
});

test("switching projects cancels old artifact reads and never displays old content", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity } },
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });
  let releaseOld!: (response: Response) => void;
  let oldSignal: AbortSignal | undefined;
  const oldRequest = new Promise<Response>((resolve) => {
    releaseOld = resolve;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.url.includes("project-a")) {
      oldSignal = request.signal;
      return oldRequest;
    }
    return Response.json({
      ...artifact("shared-id", "project-b"),
      content: "New project",
    });
  };
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const hook = renderHook(
    ({ projectId }) =>
      useProjectArtifact("http://api.test", projectId, "shared-id"),
    { wrapper, initialProps: { projectId: "project-a" } },
  );
  await waitFor(() => assert.ok(oldSignal));
  hook.rerender({ projectId: "project-b" });
  await waitFor(() =>
    assert.equal(hook.result.current.data?.content, "New project"),
  );
  assert.equal(oldSignal?.aborted, true);
  await act(async () => {
    releaseOld(
      Response.json({ ...artifact("shared-id"), content: "Old project" }),
    );
    await oldRequest;
  });
  assert.equal(hook.result.current.data?.content, "New project");
  hook.unmount();
});
