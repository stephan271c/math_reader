import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { useThreadRename } from "./use-thread-rename";

type ThreadRenameControls = ReturnType<typeof useThreadRename>;

const apiUrl = "http://api.test";
const projectId = "project-1";
const now = "2026-07-11T12:00:00.000Z";

function threadFixture(title: string): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId("thread-1"),
    preview: title,
    project_id: projectId,
    title,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function threadSummaryFixture(thread: ChatThread): ChatThreadSummary {
  return {
    created_at: thread.created_at,
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
}

test("useThreadRename updates thread caches after a successful rename", async () => {
  const controls: { current?: ThreadRenameControls } = {};
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  const originalThread = threadFixture("Thread A (2)");
  const renamedThread = threadFixture("My fork");
  queryClient.setQueryData(queryKeys.projectThreads(apiUrl, projectId), [
    originalThread,
  ]);

  function Harness() {
    controls.current = useThreadRename({ apiUrl, projectId });
    return null;
  }

  render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );
  assert.ok(controls.current);
  const calls: RecordedFetchRequest[] = [];

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return Response.json(renamedThread);
    },
    async () => {
      act(() => {
        controls.current!.startRename(originalThread);
      });
      act(() => {
        controls.current!.setRenameName("  My   fork  ");
      });
      act(() => {
        controls.current!.submitRename(originalThread);
      });
      await waitFor(() => {
        assert.equal(controls.current!.renamingThreadId, null);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "PATCH");
  assert.deepEqual(calls[0].jsonBody, { title: "My fork" });
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectThreads(apiUrl, projectId)),
    [threadSummaryFixture(renamedThread)],
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.chatThread(apiUrl, canonicalThreadId("thread-1")),
    ),
    renamedThread,
  );
});
