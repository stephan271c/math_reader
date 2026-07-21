import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { useProjectWorkspacePersistence } from "./use-project-workspace-persistence";

const API_URL = "http://api.test";
const PROJECT_A_ID = "project-a";
const PROJECT_B_ID = "project-b";

function resetWorkspaceStore(t: TestContext) {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  localStorage.clear();
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
    localStorage.clear();
  });
}

function viewerState(
  openDocumentIds: string[],
  activeDocumentId: string | null,
): ViewerState {
  return {
    activeDocumentId,
    openDocumentIds,
    documents: Object.fromEntries(
      openDocumentIds.map((documentId) => [
        documentId,
        documentId.startsWith("local-")
          ? createLocalUploadViewerDocumentSnapshot({
              error: null,
              name: `${documentId}.pdf`,
              status: "loaded",
              viewerId: documentId,
            })
          : createProjectViewerDocumentSnapshot({
              error: null,
              id: documentId,
              name: `${documentId}.pdf`,
              status: "loaded",
            }),
      ]),
    ),
  };
}

function PersistenceHarness({
  currentPageByDocument,
  isWorkspaceHydrated,
  projectId,
  threadId,
  viewerState,
}: {
  currentPageByDocument: Record<string, number>;
  isWorkspaceHydrated: boolean;
  projectId: string;
  threadId: string | null;
  viewerState: ViewerState;
}) {
  useProjectWorkspacePersistence({
    currentPageByDocument,
    isWorkspaceHydrated,
    projectDocuments: [documentFixture("doc-a"), documentFixture("doc-b")],
    projectId,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
    viewerState,
  });
  return createElement("div", { "data-thread-id": threadId ?? "" });
}

function threadFixture(threadId: string): ChatThread {
  return {
    created_at: "2026-07-15T12:00:00.000Z",
    id: canonicalThreadId(threadId),
    preview: threadId,
    project_id: PROJECT_A_ID,
    title: threadId,
    updated_at: "2026-07-15T12:00:00.000Z",
    workspaceState: {
      activeDocumentId: "doc-b",
      openDocumentIds: ["doc-b"],
      pageByDocumentId: { "doc-b": 9 },
      schemaVersion: 1,
    },
  };
}

test("project preference sync is suppressed until the viewer workspace is hydrated", async (t) => {
  resetWorkspaceStore(t);
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_A_ID, {
      activeDocumentId: "doc-a",
      openDocumentIds: ["doc-a"],
      pageByDocumentId: { "doc-a": 4 },
    });
  const before = useWorkspaceStateStore.getState().projects[PROJECT_A_ID];

  render(
    createElement(PersistenceHarness, {
      currentPageByDocument: {},
      isWorkspaceHydrated: false,
      projectId: PROJECT_A_ID,
      threadId: null,
      viewerState: viewerState([], null),
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.strictEqual(
    useWorkspaceStateStore.getState().projects[PROJECT_A_ID],
    before,
  );
});

for (const threadId of [null, "thread-a"] as const) {
  test(`project preference persists actual viewer state ${threadId ? "with" : "without"} a selected thread`, async (t) => {
    resetWorkspaceStore(t);
    const state = viewerState(["local-preview", "doc-a"], "local-preview");

    render(
      createElement(PersistenceHarness, {
        currentPageByDocument: { "local-preview": 12, "doc-a": 5 },
        isWorkspaceHydrated: true,
        projectId: PROJECT_A_ID,
        threadId,
        viewerState: state,
      }),
    );

    await waitFor(() => {
      const preference =
        useWorkspaceStateStore.getState().projects[PROJECT_A_ID];
      assert.deepEqual(preference?.activeDocumentId, "doc-a");
      assert.deepEqual(preference?.openDocumentIds, ["doc-a"]);
      assert.deepEqual(preference?.pageByDocumentId, { "doc-a": 5 });
      assert.match(preference?.updatedAt ?? "", /^\d{4}-\d{2}-\d{2}T/);
    });
  });
}

test("selected-thread viewer changes update only the project preference", async (t) => {
  resetWorkspaceStore(t);
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const queryClient = new QueryClient();
  const cachedThread = threadFixture("thread-a");
  queryClient.setQueryData(
    queryKeys.chatThread(API_URL, cachedThread.id),
    cachedThread,
  );
  const firstState = viewerState(["doc-a"], "doc-a");
  const secondState = viewerState(["doc-a", "doc-b"], "doc-b");
  const view = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: { "doc-a": 2 },
        isWorkspaceHydrated: true,
        projectId: PROJECT_A_ID,
        threadId: cachedThread.id,
        viewerState: firstState,
      }),
    ),
  );
  await waitFor(() => {
    assert.deepEqual(
      useWorkspaceStateStore.getState().projects[PROJECT_A_ID]?.openDocumentIds,
      ["doc-a"],
    );
  });

  view.rerender(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: { "doc-a": 2, "doc-b": 7 },
        isWorkspaceHydrated: true,
        projectId: PROJECT_A_ID,
        threadId: cachedThread.id,
        viewerState: secondState,
      }),
    ),
  );

  await waitFor(() => {
    const preference = useWorkspaceStateStore.getState().projects[PROJECT_A_ID];
    assert.equal(preference?.activeDocumentId, "doc-b");
    assert.deepEqual(preference?.openDocumentIds, ["doc-a", "doc-b"]);
    assert.deepEqual(preference?.pageByDocumentId, {
      "doc-a": 2,
      "doc-b": 7,
    });
    assert.match(preference?.updatedAt ?? "", /^\d{4}-\d{2}-\d{2}T/);
  });
  assert.deepEqual(requests, []);
  assert.strictEqual(
    queryClient.getQueryData(queryKeys.chatThread(API_URL, cachedThread.id)),
    cachedThread,
  );
  queryClient.clear();
});

test("changing only the selected thread does not write thread snapshots", async (t) => {
  resetWorkspaceStore(t);
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const queryClient = new QueryClient();
  const threadA = threadFixture("thread-a");
  const threadB = threadFixture("thread-b");
  queryClient.setQueryData(queryKeys.chatThread(API_URL, threadA.id), threadA);
  queryClient.setQueryData(queryKeys.chatThread(API_URL, threadB.id), threadB);
  const state = viewerState(["doc-a"], "doc-a");
  const renderHarness = (threadId: string) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: { "doc-a": 3 },
        isWorkspaceHydrated: true,
        projectId: PROJECT_A_ID,
        threadId,
        viewerState: state,
      }),
    );
  const view = render(renderHarness(threadA.id));
  await waitFor(() => {
    assert.equal(
      useWorkspaceStateStore.getState().projects[PROJECT_A_ID]
        ?.activeDocumentId,
      "doc-a",
    );
  });
  const projectPreference =
    useWorkspaceStateStore.getState().projects[PROJECT_A_ID];

  view.rerender(renderHarness(threadB.id));
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(requests, []);
  assert.strictEqual(
    useWorkspaceStateStore.getState().projects[PROJECT_A_ID],
    projectPreference,
  );
  assert.strictEqual(
    queryClient.getQueryData(queryKeys.chatThread(API_URL, threadA.id)),
    threadA,
  );
  assert.strictEqual(
    queryClient.getQueryData(queryKeys.chatThread(API_URL, threadB.id)),
    threadB,
  );
  queryClient.clear();
});

test("project-scoped sync never writes an obsolete viewer into the replacement project", async (t) => {
  resetWorkspaceStore(t);
  const stateA = viewerState(["doc-a"], "doc-a");
  const stateB = viewerState(["doc-b"], "doc-b");
  const view = render(
    createElement(PersistenceHarness, {
      currentPageByDocument: { "doc-a": 2 },
      isWorkspaceHydrated: true,
      projectId: PROJECT_A_ID,
      threadId: "thread-a",
      viewerState: stateA,
    }),
  );
  await waitFor(() => {
    assert.deepEqual(
      useWorkspaceStateStore.getState().projects[PROJECT_A_ID]?.openDocumentIds,
      ["doc-a"],
    );
  });

  view.rerender(
    createElement(PersistenceHarness, {
      currentPageByDocument: { "doc-b": 8 },
      isWorkspaceHydrated: true,
      projectId: PROJECT_B_ID,
      threadId: "thread-b",
      viewerState: stateB,
    }),
  );

  await waitFor(() => {
    const projects = useWorkspaceStateStore.getState().projects;
    assert.deepEqual(projects[PROJECT_A_ID]?.openDocumentIds, ["doc-a"]);
    assert.deepEqual(projects[PROJECT_B_ID]?.openDocumentIds, ["doc-b"]);
  });
});
