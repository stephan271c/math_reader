import "@/test/dom-test-setup";

import { QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "./pdf-workspace-hydration-failure-surface";
import {
  API_URL,
  createQueryClient,
  PROJECT_ID,
  PROJECT_SCOPE,
  requireHydrationFailureView,
  SyncHarness,
  workspaceState,
} from "./use-pdf-workspace-sync-test-support";

test(
  "hydration recovery remains one inline surface until its target changes",
  { timeout: 10_000 },
  async (t) => {
    const failureMessage = "persistent hydration failure";
    const queryClient = createQueryClient();
    let openAttempts = 0;
    t.mock.method(console, "error", () => undefined);

    const renderHarness = (projectDocumentsReadyForWorkspaceSync: boolean) =>
      createElement(
        SearchParamsContext.Provider,
        { value: new URLSearchParams() },
        createElement(
          QueryClientProvider,
          { client: queryClient },
          createElement(SyncHarness, {
            currentPageByDocument: {},
            initialViewerState: {
              activeDocumentId: null,
              documents: {},
              openDocumentIds: [],
            },
            onOpenDocument: async () => {
              openAttempts += 1;
              throw new Error(failureMessage);
            },
            projectDocumentsReadyForWorkspaceSync,
          }),
        ),
      );

    const view = render(renderHarness(true));
    await waitFor(() => {
      assert.equal(openAttempts, 1);
      assert.equal(view.getAllByRole("alert").length, 1);
      assert.equal(
        view.getByRole("heading", {
          name: "Failed to load PDF workspace",
        }).tagName,
        "H2",
      );
      assert.ok(view.getByText(failureMessage));
      assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
    });
    const initialSurface = view.getByRole("alert").parentElement;
    assert.ok(initialSurface);

    await act(async () => Promise.resolve());
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.ok(view.getByText(failureMessage));

    view.rerender(renderHarness(true));
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(openAttempts, 1);
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

    view.rerender(renderHarness(false));
    await waitFor(() => {
      assert.equal(view.queryByRole("alert"), null);
    });
  },
);

test("inline hydration recovery normalizes blank and non-Error failures", () => {
  const failure = {
    error: new Error("   "),
    retry: () => false,
    targetKey: "target-a",
  };
  const view = render(
    createElement(PdfWorkspaceHydrationFailureSurface, { failure }),
  );

  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
  view.rerender(
    createElement(PdfWorkspaceHydrationFailureSurface, {
      failure: { ...failure, error: "not-an-error" },
    }),
  );
  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
});

test("inline hydration Retry preserves unrelated documents and admits the current target once", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: unknown[] = [];
  const openedDocumentIds: string[] = [];
  const viewerStates: ViewerState[] = [];
  let openAttempts = 0;
  let failOpen = true;
  let releaseRetryOpen!: () => void;
  const retryOpenReleased = new Promise<void>((resolve) => {
    releaseRetryOpen = resolve;
  });
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(await request.clone().json());
    return Response.json(workspaceState(2));
  };

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: { "stale-doc": 1 },
          initialViewerState: {
            activeDocumentId: "stale-doc",
            documents: {
              "stale-doc": createProjectViewerDocumentSnapshot({
                error: null,
                id: "stale-doc",
                name: "Stale.pdf",
                status: "loaded",
              }),
            },
            openDocumentIds: ["stale-doc"],
          },
          onOpenDocument: async (documentId) => {
            openAttempts += 1;
            openedDocumentIds.push(documentId);
            if (failOpen) throw new Error("transient open failure");
            await retryOpenReleased;
          },
          onViewerState: (viewerState) => viewerStates.push(viewerState),
          projectDocuments: [
            documentFixture("stale-doc"),
            documentFixture("backend-doc"),
          ],
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText("transient open failure"));
    assert.equal(view.getAllByRole("alert").length, 1);
    assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, ["stale-doc"]);
  });
  const initialSurface = view.getByRole("alert").parentElement;
  assert.ok(initialSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(view.getByRole("alert").parentElement, initialSurface);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

  failOpen = false;
  const retry = view.getByRole("button", { name: "Retry" });
  await act(async () => {
    retry.click();
    retry.click();
  });
  await waitFor(() => assert.equal(openAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await act(async () => Promise.resolve());
  assert.deepEqual(requests, []);
  assert.deepEqual(openedDocumentIds, ["backend-doc", "backend-doc"]);
  assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, ["stale-doc"]);

  await act(async () => releaseRetryOpen());
  await waitFor(() => {
    assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, [
      "stale-doc",
      "backend-doc",
    ]);
    assert.equal(viewerStates.at(-1)?.activeDocumentId, "backend-doc");
    assert.equal(view.queryByRole("alert"), null);
  });
  await act(async () => Promise.resolve());
  assert.deepEqual(requests, []);
});

test("an immediate retry failure updates one inline target surface", async (t) => {
  const queryClient = createQueryClient();
  const initialFailure = "initial hydration failure";
  const replacementFailure = "replacement hydration failure";
  let openAttempts = 0;
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
  t.mock.method(console, "error", () => undefined);

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onHydrationFailureView: captureFailure,
          onOpenDocument: async () => {
            openAttempts += 1;
            throw new Error(
              openAttempts === 1 ? initialFailure : replacementFailure,
            );
          },
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText(initialFailure));
    assert.ok(currentFailure);
  });
  const initialTargetKey =
    requireHydrationFailureView(currentFailure).targetKey;

  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => {
    assert.equal(openAttempts, 2);
    assert.ok(view.getByText(replacementFailure));
    assert.ok(currentFailure);
    assert.equal(currentFailure.targetKey, initialTargetKey);
  });
  assert.equal(view.queryByText(initialFailure), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  const replacementSurface = view.getByRole("alert").parentElement;
  assert.ok(replacementSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts, 2);
  assert.equal(view.getByRole("alert").parentElement, replacementSurface);
});

test("inline hydration recovery follows the current target and captured retry is inert after unmount", async (t) => {
  const queryClient = createQueryClient();
  const openAttempts: string[] = [];
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
  t.mock.method(console, "error", () => undefined);

  const renderHarness = (selectedDocumentIds: string[]) =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          hasDocumentIdsQuery: true,
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onHydrationFailureView: captureFailure,
          onOpenDocument: async (documentId) => {
            openAttempts.push(documentId);
            throw new Error(`${documentId} failed`);
          },
          projectDocuments: [
            documentFixture("doc-a"),
            documentFixture("doc-b"),
          ],
          scope: PROJECT_SCOPE,
          selectedDocumentIds,
          threadWorkspace: null,
        }),
      ),
    );

  const view = render(renderHarness(["doc-a"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a"]);
    assert.ok(view.getByText("doc-a failed"));
    assert.ok(currentFailure);
  });
  const targetAKey = requireHydrationFailureView(currentFailure).targetKey;
  const capturedTargetARetry =
    requireHydrationFailureView(currentFailure).retry;

  view.rerender(renderHarness(["doc-b"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);
    assert.ok(view.getByText("doc-b failed"));
    assert.ok(currentFailure);
    assert.notEqual(currentFailure.targetKey, targetAKey);
  });
  assert.equal(view.queryByText("doc-a failed"), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  assert.equal(capturedTargetARetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);

  const capturedRetry = requireHydrationFailureView(currentFailure).retry;
  const attemptCount = openAttempts.length;
  view.unmount();

  assert.equal(capturedRetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts.length, attemptCount);
});

test("selected document route sync stays gated until retry reaches hydrated", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const selectedDocumentUpdates: Array<{
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }> = [];
  let openAttempts = 0;
  let failOpen = true;
  let releaseRetryOpen!: () => void;
  const retryOpenReleased = new Promise<void>((resolve) => {
    releaseRetryOpen = resolve;
  });
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  // `missing-doc` is intentionally absent from `projectDocuments` so the route
  // carries an id the viewer cannot open, producing a route/viewer mismatch that
  // drives `setSelectedDocumentIds`. After the document-contracts refactor the
  // hydration flow performs a bounded summary lookup for such missing ids; answer
  // it with no matches so `missing-doc` stays filtered out of the desired target.
  globalThis.fetch = async () => Response.json([]);

  const view = render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          hasDocumentIdsQuery: true,
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onOpenDocument: async () => {
            openAttempts += 1;
            if (failOpen) throw new Error("transient route open failure");
            await retryOpenReleased;
          },
          projectDocuments: [documentFixture("backend-doc")],
          scope: PROJECT_SCOPE,
          selectedDocumentIds: ["backend-doc", "missing-doc"],
          setSelectedDocumentIds: (input) => {
            selectedDocumentUpdates.push(input);
          },
          threadWorkspace: null,
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText("transient route open failure"));
  });
  assert.deepEqual(selectedDocumentUpdates, []);

  failOpen = false;
  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => assert.equal(openAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(selectedDocumentUpdates, []);

  releaseRetryOpen();
  await waitFor(() => {
    assert.equal(view.queryByRole("alert"), null);
    assert.ok(selectedDocumentUpdates.length > 0);
    assert.deepEqual(selectedDocumentUpdates.at(-1), {
      documentIds: ["backend-doc"],
      visibleScope: {
        apiUrl: API_URL,
        projectId: PROJECT_ID,
        threadId: null,
      },
    });
  });
});
