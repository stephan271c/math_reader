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
