import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import type { LocalUploadDraft } from "./local-upload-types";
import { useLocalUploadDraftRuntime } from "./use-local-upload-runtime";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function renderLocalUploadDraftRuntimeHarness(viewerState: ViewerState) {
  const queryClient = createTestQueryClient();
  let runtime!: ReturnType<typeof useLocalUploadDraftRuntime>;

  function Harness() {
    runtime = useLocalUploadDraftRuntime({
      apiUrl: "http://api.test",
      projectId: "project-1",
      viewerState,
    });
    return null;
  }

  const rendered = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );

  return {
    getDrafts: () => runtime.localUploadDraftsRef.current,
    rememberDraft: (draft: LocalUploadDraft) => {
      act(() => {
        runtime.rememberLocalUploadDraft(draft);
      });
    },
    unmount: () => {
      rendered.unmount();
      queryClient.clear();
    },
  };
}

test("local upload draft runtime forgets drafts whose viewer document is not open", async () => {
  const tempId = "viewer-temp";
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftRuntimeHarness({
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {
      [tempId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: tempId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });

  harness.rememberDraft({
    tempId,
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
    backendDocumentId: "backend-doc",
  });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });

  harness.unmount();
});

function renderScopedLocalUploadDraftRuntimeHarness({
  initialApiUrl = "http://api.test",
  initialProjectId,
  initialViewerState,
}: {
  initialApiUrl?: string;
  initialProjectId: string;
  initialViewerState: ViewerState;
}) {
  const queryClient = createTestQueryClient();
  let apiUrl = initialApiUrl;
  let projectId = initialProjectId;
  let runtime!: ReturnType<typeof useLocalUploadDraftRuntime>;
  let viewerState = initialViewerState;
  const getViewerState = () => viewerState;
  const identity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () =>
      runtime.localUploadBackendDocumentIds,
    getViewerState,
  });

  function Harness({
    nextApiUrl,
    nextProjectId,
    nextViewerState,
  }: {
    nextApiUrl: string;
    nextProjectId: string;
    nextViewerState: ViewerState;
  }) {
    runtime = useLocalUploadDraftRuntime({
      apiUrl: nextApiUrl,
      projectId: nextProjectId,
      viewerState: nextViewerState,
    });
    return null;
  }

  const rendered = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness, {
        nextApiUrl: apiUrl,
        nextProjectId: projectId,
        nextViewerState: viewerState,
      }),
    ),
  );

  return {
    getDrafts: () => runtime.localUploadDraftsRef.current,
    identity,
    rememberDraft: (draft: LocalUploadDraft) => {
      act(() => {
        runtime.rememberLocalUploadDraft(draft);
      });
    },
    rerender: (next: {
      apiUrl?: string;
      projectId?: string;
      viewerState?: ViewerState;
    }) => {
      apiUrl = next.apiUrl ?? apiUrl;
      projectId = next.projectId ?? projectId;
      viewerState = next.viewerState ?? viewerState;
      rendered.rerender(
        createElement(
          QueryClientProvider,
          { client: queryClient },
          createElement(Harness, {
            nextApiUrl: apiUrl,
            nextProjectId: projectId,
            nextViewerState: viewerState,
          }),
        ),
      );
    },
    updateDraft: (
      tempId: string,
      patch: Parameters<typeof runtime.updateLocalUploadDraft>[1],
    ) => {
      act(() => {
        runtime.updateLocalUploadDraft(tempId, patch);
      });
    },
    unmount: () => {
      rendered.unmount();
      queryClient.clear();
    },
  };
}

test("local upload runtime keeps ensured project draft through project selection rerender", async () => {
  const tempId = "viewer-created";
  const file = new File(["pdf"], "Created.pdf", { type: "application/pdf" });
  const viewerState: ViewerState = {
    activeDocumentId: tempId,
    openDocumentIds: [tempId],
    documents: {
      [tempId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: tempId,
        name: "Created.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const harness = renderScopedLocalUploadDraftRuntimeHarness({
    initialProjectId: "",
    initialViewerState: viewerState,
  });

  try {
    harness.rememberDraft({
      tempId,
      projectId: "project-created",
      fileName: "Created.pdf",
      file,
    });

    await waitFor(() => {
      assert.equal(harness.getDrafts()[tempId]?.projectId, "project-created");
    });
    assert.equal(harness.identity.backendDocumentIdForViewerId(tempId), null);

    act(() => {
      harness.rerender({ projectId: "project-created" });
    });

    await waitFor(() => {
      assert.equal(harness.getDrafts()[tempId]?.projectId, "project-created");
    });

    harness.updateDraft(tempId, {
      backendDocumentId: "backend-created",
      projectId: "project-created",
    });

    await waitFor(() => {
      assert.equal(
        harness.identity.backendDocumentIdForViewerId(tempId),
        "backend-created",
      );
    });
  } finally {
    harness.unmount();
  }
});
