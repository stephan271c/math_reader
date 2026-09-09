import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { useProjectWorkspacePersistence } from "./use-project-workspace-persistence";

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
  isWorkspaceRestored,
  projectId,
  viewerState,
}: {
  currentPageByDocument: Record<string, number>;
  isWorkspaceRestored: boolean;
  projectId: string;
  viewerState: ViewerState;
}) {
  useProjectWorkspacePersistence({
    currentPageByDocument,
    isWorkspaceRestored,
    projectDocuments: [documentFixture("doc-a"), documentFixture("doc-b")],
    projectId,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
    viewerState,
  });
  return null;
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
      isWorkspaceRestored: false,
      projectId: PROJECT_A_ID,
      viewerState: viewerState([], null),
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.strictEqual(
    useWorkspaceStateStore.getState().projects[PROJECT_A_ID],
    before,
  );
});

test("project preference persists the current backend viewer workspace", async (t) => {
  resetWorkspaceStore(t);
  const state = viewerState(["local-preview", "doc-a"], "local-preview");

  render(
    createElement(PersistenceHarness, {
      currentPageByDocument: { "local-preview": 12, "doc-a": 5 },
      isWorkspaceRestored: true,
      projectId: PROJECT_A_ID,
      viewerState: state,
    }),
  );
  await waitFor(() => {
    const preference = useWorkspaceStateStore.getState().projects[PROJECT_A_ID];
    assert.equal(preference?.activeDocumentId, "doc-a");
    assert.deepEqual(preference?.openDocumentIds, ["doc-a"]);
    assert.deepEqual(preference?.pageByDocumentId, { "doc-a": 5 });
    assert.match(preference?.updatedAt ?? "", /^\d{4}-\d{2}-\d{2}T/);
  });
});

test("project replacement persists each matching viewer workspace", async (t) => {
  resetWorkspaceStore(t);
  const stateA = viewerState(["doc-a"], "doc-a");
  const stateB = viewerState(["doc-b"], "doc-b");
  const view = render(
    createElement(PersistenceHarness, {
      currentPageByDocument: { "doc-a": 2 },
      isWorkspaceRestored: true,
      projectId: PROJECT_A_ID,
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
      isWorkspaceRestored: true,
      projectId: PROJECT_B_ID,
      viewerState: stateB,
    }),
  );

  await waitFor(() => {
    const projects = useWorkspaceStateStore.getState().projects;
    assert.deepEqual(projects[PROJECT_A_ID]?.openDocumentIds, ["doc-a"]);
    assert.deepEqual(projects[PROJECT_B_ID]?.openDocumentIds, ["doc-b"]);
  });
});
