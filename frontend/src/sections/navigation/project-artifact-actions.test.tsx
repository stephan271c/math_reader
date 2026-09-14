import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, renderHook, waitFor } from "@testing-library/react";
import {
  QueryClient,
  QueryClientProvider,
  type InfiniteData,
} from "@tanstack/react-query";
import type { ReactNode } from "react";

import { useProjectArtifact } from "@/hooks/use-project-artifacts";
import type { ProjectArtifactPageRead } from "@/lib/api-client/types.gen";
import { queryKeys } from "@/lib/query-keys";
import { useProjectArtifactActions } from "./project-artifact-actions";

const PROJECT_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const ARTIFACT_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
const DATE = "2026-09-13T12:00:00Z";

test("artifact actions publish renamed and removed artifacts to project caches", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  const artifact = {
    id: ARTIFACT_ID,
    project_id: PROJECT_ID,
    filename: "notes.md",
    title: "Reading notes",
    created_at: DATE,
    updated_at: DATE,
  };
  const removedArtifactIds: string[] = [];
  const requests: Array<{ body?: unknown; method: string }> = [];
  queryClient.setQueryData<InfiniteData<ProjectArtifactPageRead>>(
    queryKeys.projectArtifacts(PROJECT_ID),
    {
      pageParams: [null],
      pages: [{ items: [artifact], next_cursor: null }],
    },
  );
  queryClient.setQueryData(queryKeys.projectArtifact(PROJECT_ID, ARTIFACT_ID), {
    ...artifact,
    citation_parts: [],
    content: "# Original content",
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(
      new URL(request.url).pathname,
      `/api/v1/projects/${PROJECT_ID}/artifacts/${ARTIFACT_ID}`,
    );
    if (request.method === "PATCH") {
      const body = await request.json();
      requests.push({ body, method: request.method });
      return Response.json({
        ...artifact,
        title: "Renamed notes",
        updated_at: "2026-09-13T12:01:00Z",
      });
    }
    assert.equal(request.method, "DELETE");
    requests.push({ method: request.method });
    return new Response(null, { status: 204 });
  };
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const hook = renderHook(
    () =>
      useProjectArtifactActions({
        apiUrl: "http://api.test",
        onRemoved: (artifactId) => removedArtifactIds.push(artifactId),
        projectId: PROJECT_ID,
      }),
    { wrapper },
  );

  act(() => hook.result.current.startRename(artifact));
  act(() => hook.result.current.setRenameTitle("  Renamed   notes "));
  act(() => hook.result.current.submitRename(artifact));
  await waitFor(() => {
    assert.equal(hook.result.current.renamePending, false);
    const cached = queryClient.getQueryData<
      InfiniteData<ProjectArtifactPageRead>
    >(queryKeys.projectArtifacts(PROJECT_ID));
    assert.equal(cached?.pages[0]?.items[0]?.title, "Renamed notes");
    assert.deepEqual(
      queryClient.getQueryData(
        queryKeys.projectArtifact(PROJECT_ID, ARTIFACT_ID),
      ),
      {
        ...artifact,
        citation_parts: [],
        content: "# Original content",
        title: "Renamed notes",
        updated_at: "2026-09-13T12:01:00Z",
      },
    );
  });

  const renamedArtifact = { ...artifact, title: "Renamed notes" };
  act(() => hook.result.current.requestRemoval(renamedArtifact));
  act(() => hook.result.current.confirmRemoval());
  await waitFor(() => {
    assert.equal(hook.result.current.removePending, false);
    const cached = queryClient.getQueryData<
      InfiniteData<ProjectArtifactPageRead>
    >(queryKeys.projectArtifacts(PROJECT_ID));
    assert.deepEqual(cached?.pages[0]?.items, []);
    assert.equal(
      queryClient.getQueryData(
        queryKeys.projectArtifact(PROJECT_ID, ARTIFACT_ID),
      ),
      null,
    );
  });

  assert.deepEqual(requests, [
    { body: { title: "Renamed notes" }, method: "PATCH" },
    { method: "DELETE" },
  ]);
  assert.deepEqual(removedArtifactIds, [ARTIFACT_ID]);
  hook.unmount();
});

for (const cached of [true, false]) {
  test(`rename survives a stale ${cached ? "cached" : "initial"} detail read started during the PATCH`, async (t) => {
    const originalFetch = globalThis.fetch;
    const queryClient = new QueryClient({
      defaultOptions: {
        mutations: { gcTime: Infinity, retry: false },
        queries: { gcTime: Infinity, retry: false, staleTime: 60_000 },
      },
    });
    const artifact = {
      id: ARTIFACT_ID,
      project_id: PROJECT_ID,
      filename: "notes.md",
      title: "Original title",
      created_at: DATE,
      updated_at: DATE,
    };
    const original = {
      ...artifact,
      content: "Original content",
      citation_parts: [],
    };
    const renamed = {
      ...artifact,
      title: "Renamed notes",
      updated_at: "2026-09-13T12:01:00Z",
    };
    const current = {
      ...renamed,
      content: "Current content",
      citation_parts: [],
    };
    const pendingRename = Promise.withResolvers<Response>();
    const staleRead = Promise.withResolvers<Response>();
    let patchStarted = false;
    let oldReadSignal: AbortSignal | undefined;
    if (cached) {
      queryClient.setQueryData(
        queryKeys.projectArtifact(PROJECT_ID, ARTIFACT_ID),
        original,
        { updatedAt: 1 },
      );
    }
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      if (request.method === "PATCH") {
        patchStarted = true;
        return pendingRename.promise;
      }
      assert.equal(request.method, "GET");
      if (!oldReadSignal) {
        oldReadSignal = request.signal;
        return staleRead.promise;
      }
      return Response.json(current);
    };
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );
    const actions = renderHook(
      () =>
        useProjectArtifactActions({
          apiUrl: "http://api.test",
          projectId: PROJECT_ID,
          onRemoved: () => {},
        }),
      { wrapper },
    );
    let unmountDetail = () => {};
    t.after(async () => {
      await act(async () => {
        pendingRename.resolve(Response.json(renamed));
        staleRead.resolve(Response.json(original));
        await Promise.all([pendingRename.promise, staleRead.promise]);
        unmountDetail();
        actions.unmount();
        queryClient.clear();
      });
      globalThis.fetch = originalFetch;
    });
    act(() => actions.result.current.startRename(artifact));
    act(() => actions.result.current.setRenameTitle("Renamed notes"));
    act(() => actions.result.current.submitRename(artifact));
    await waitFor(() => assert.equal(patchStarted, true));
    const detail = renderHook(
      () => useProjectArtifact("http://api.test", PROJECT_ID, ARTIFACT_ID),
      { wrapper },
    );
    unmountDetail = detail.unmount;
    await waitFor(() => assert.ok(oldReadSignal));
    await act(async () => {
      pendingRename.resolve(Response.json(renamed));
      await pendingRename.promise;
    });
    await waitFor(() =>
      assert.equal(actions.result.current.renamePending, false),
    );
    await act(async () => {
      staleRead.resolve(Response.json(original));
      await staleRead.promise;
    });
    await waitFor(() => assert.equal(detail.result.current.isFetching, false));
    assert.deepEqual(detail.result.current.data, current);
    assert.equal(oldReadSignal?.aborted, true);
  });
}
