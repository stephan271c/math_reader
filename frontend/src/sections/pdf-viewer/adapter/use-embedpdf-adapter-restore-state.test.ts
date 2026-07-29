import "@/test/dom-test-setup";

import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { act, renderHook } from "@testing-library/react";
import assert from "node:assert/strict";
import { test } from "node:test";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import { PdfWorkspaceHydrationCoordinator } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-coordinator";
import {
  ManualGuardScheduler,
  createScrollHarness,
} from "./use-embedpdf-adapter-page-restore-test-support";
import {
  createHydrationDeadlineScheduler,
  createStatefulDocumentManager,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";
import { PdfHydrationTimeoutError } from "./pdf-adapter-errors";
import { usePageRestoreWorkaround } from "./use-page-restore-workaround";

test("PDF adapter keeps a cold restore pending until a layout-backed retry confirms it and then accepts page one", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  let open!: Promise<void>;
  act(() => {
    open = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => {
      assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
        "backend-doc",
      ]);
      assert.equal(
        harness.adapter.snapshot.viewerState.activeDocumentId,
        "backend-doc",
      );
      assert.equal(
        harness.adapter.snapshot.currentPageByDocument["backend-doc"],
        undefined,
      );
      assert.equal(scroll.getCurrentPage("backend-doc"), 1);
      assert.equal(scroll.getPhysicalPage("backend-doc"), 1);
      assert.equal(scroll.scrollCalls.length > 0, true);
    });
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    undefined,
  );

  const preLayoutScrollCount = scroll.scrollCalls.length;
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  assert.equal(scroll.scrollCalls.length > preLayoutScrollCount, true);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 4);
  await act(async () => open);

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
    assert.equal(scroll.getCurrentPage("backend-doc"), 4);
    assert.equal(scroll.getPhysicalPage("backend-doc"), 4);
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      1,
    ),
  );
});

test("a hydration page-restore deadline becomes a typed recoverable failure", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const deadline = createHydrationDeadlineScheduler();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    hydrationDeadline: { scheduler: deadline.scheduler, timeoutMs: 1 },
    scroll: scroll.scroll,
  });
  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );

  let restore!: Promise<void>;
  act(() => {
    restore = harness.adapter.actions.openBackendDocumentForHydration(
      documentFixture("backend-doc"),
      { autoActivate: false, initialPageNumber: 4 },
    );
  });
  const timedOut = assert.rejects(
    restore,
    (error) =>
      error instanceof PdfHydrationTimeoutError &&
      error.operation === "page-restore",
  );
  await waitFor(() => assert.equal(scroll.scrollCalls.length > 0, true));

  await act(async () => {
    deadline.expire();
    await timedOut;
  });
  assert.equal(deadline.activeCount(), 0);
  assert.equal(harness.adapter.viewerMount.enabled, false);
});

test("PDF adapter temporarily guards a scoped page change before layout-ready", async (t) => {
  const scroll = createScrollHarness();
  const scheduler = new ManualGuardScheduler();
  const publishedPages: number[] = [];
  const hook = renderHook(() =>
    usePageRestoreWorkaround({
      guardScheduler: scheduler,
      isDocumentOpen: () => true,
      scrollRef: { current: scroll.scroll },
      setDocumentCurrentPage: (_documentId, pageNumber) => {
        publishedPages.push(pageNumber);
      },
    }),
  );
  const unsubscribe = scroll.scroll.onPageChange((event) => {
    hook.result.current.handleDocumentPageChange(
      event.documentId,
      event.pageNumber,
    );
  });
  t.after(unsubscribe);

  let restore!: Promise<void>;
  act(() => {
    restore = hook.result.current.restoreDocumentPage("backend-doc", 4);
  });
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 4 });
  await act(async () => restore);

  assert.deepEqual(publishedPages, [4]);

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  assert.deepEqual(publishedPages, [4]);

  assert.equal(scheduler.pendingCount(), 1);
  act(() => scheduler.advance(749));
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  assert.deepEqual(publishedPages, [4]);

  act(() => scheduler.advance(1));
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  assert.deepEqual(publishedPages, [4, 1]);
  hook.unmount();
  assert.equal(scheduler.pendingCount(), 0);
});

test("PDF adapter cancels a provisional guard when its owner unmounts", async () => {
  const scroll = createScrollHarness();
  const scheduler = new ManualGuardScheduler();
  const hook = renderHook(() =>
    usePageRestoreWorkaround({
      guardScheduler: scheduler,
      isDocumentOpen: () => true,
      scrollRef: { current: scroll.scroll },
      setDocumentCurrentPage: () => undefined,
    }),
  );

  let restore!: Promise<void>;
  act(() => {
    restore = hook.result.current.restoreDocumentPage("backend-doc", 4);
  });
  act(() => {
    hook.result.current.handleDocumentPageChange("backend-doc", 4);
  });
  await act(async () => restore);
  assert.equal(scheduler.pendingCount(), 1);

  hook.unmount();

  assert.equal(scheduler.pendingCount(), 0);
  act(() => scheduler.advance(750));
  assert.equal(scheduler.pendingCount(), 0);
});

test("PDF adapter rejects a layout-ready restore that returns without changing viewer truth", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  scroll.queueScrollOutcome("backend-doc", {});

  let restore!: Promise<void>;
  act(() => {
    restore = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });
  await act(async () => {
    await assert.rejects(
      restore,
      /PDF viewer did not restore document backend-doc to page 4\./,
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    1,
  );
  assert.equal(scroll.getCurrentPage("backend-doc"), 1);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 1);
});

test("settled ineffective adapter restore reaches the coordinator failure surface", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  scroll.queueScrollOutcome("backend-doc", {});

  const failures: Array<{
    error: unknown;
    type: string;
    viewerDocumentId?: string;
  }> = [];
  const coordinator = new PdfWorkspaceHydrationCoordinator({
    activateDocument: harness.adapter.actions.activateDocument,
    getViewerSnapshot: harness.adapter.selectors.getViewerSnapshot,
    openDocument: harness.adapter.actions.openBackendDocument,
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      harness.adapter.snapshot.viewerState.openDocumentIds.find(
        (documentId) => documentId === backendDocumentId,
      ) ?? null,
    reportFailure: (failure) => failures.push(failure),
  });

  act(() => {
    coordinator.offerDesiredState({
      kind: "target",
      targetKey: "ineffective-restore",
      scope: {
        apiUrl: "http://api.test",
        projectId: "project-1",
        threadId: "thread-1",
      },
      source: "thread-workspace",
      documents: [
        {
          document: documentFixture("backend-doc"),
          options: { initialPageNumber: 4 },
        },
      ],
      desiredActiveDocumentId: "backend-doc",
    });
  });

  await waitFor(() => assert.equal(coordinator.getSnapshot().status, "failed"));
  assert.equal(failures.length, 1);
  assert.equal(failures[0]?.type, "page-failed");
  assert.equal(failures[0]?.viewerDocumentId, "backend-doc");
  assert.match(String(failures[0]?.error), /did not restore document/);
  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    1,
  );
  assert.equal(scroll.getCurrentPage("backend-doc"), 1);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 1);
});

test("PDF adapter accepts a layout-ready scroll that changes scoped truth and then throws", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  scroll.queueScrollOutcome("backend-doc", {
    currentPage: 4,
    error: new Error("late scroll error"),
    physicalPage: 4,
  });

  await act(async () => {
    await assert.doesNotReject(() =>
      harness.adapter.actions.openBackendDocument(
        documentFixture("backend-doc"),
        { initialPageNumber: 4 },
      ),
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    4,
  );
  assert.equal(scroll.getCurrentPage("backend-doc"), 4);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 4);
});

test("PDF adapter preserves the command error when a thrown layout-ready scroll has no effect", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });
  const commandError = new Error("scroll command failed");

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  scroll.queueScrollOutcome("backend-doc", { error: commandError });

  let restore!: Promise<void>;
  act(() => {
    restore = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });
  await act(async () => {
    await assert.rejects(restore, (error) => error === commandError);
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 3 });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      3,
    ),
  );
});

test("page restore preserves thrown null and undefined across post-attempt truth failures", async () => {
  const noReadError = Symbol("no current-page error");
  const cases: Array<{
    commandError: null | undefined;
    currentPageError: Error | typeof noReadError;
  }> = [
    { commandError: null, currentPageError: noReadError },
    { commandError: undefined, currentPageError: noReadError },
    {
      commandError: null,
      currentPageError: new Error("current-page read failed"),
    },
    {
      commandError: undefined,
      currentPageError: new Error("current-page read failed"),
    },
  ];

  for (const { commandError, currentPageError } of cases) {
    const scroll = {
      forDocument: () => ({
        getCurrentPage: () => {
          if (currentPageError !== noReadError) {
            throw currentPageError;
          }
          return 1;
        },
        scrollToPage: () => {
          throw commandError;
        },
      }),
    } as unknown as ScrollCapability;
    const hook = renderHook(() =>
      usePageRestoreWorkaround({
        isDocumentOpen: () => true,
        scrollRef: { current: scroll },
        setDocumentCurrentPage: () => {},
      }),
    );

    act(() => {
      hook.result.current.handleDocumentLayoutReady("backend-doc", 1);
    });
    let restore!: Promise<void>;
    act(() => {
      restore = hook.result.current.restoreDocumentPage("backend-doc", 4);
    });
    let rejection: unknown = Symbol("restore did not reject");
    await act(async () => {
      await restore.then(
        () => {},
        (error: unknown) => {
          rejection = error;
        },
      );
    });

    assert.equal(rejection, commandError);
    hook.unmount();
  }
});

test("synchronous confirming events publish once whether the scroll returns or throws", async (t) => {
  const scroll = createScrollHarness();
  const publishedPages: number[] = [];
  const scrollRef = { current: scroll.scroll };
  const hook = renderHook(() =>
    usePageRestoreWorkaround({
      isDocumentOpen: () => true,
      scrollRef,
      setDocumentCurrentPage: (_documentId, pageNumber) => {
        publishedPages.push(pageNumber);
      },
    }),
  );
  const unsubscribe = scroll.scroll.onPageChange((event) => {
    hook.result.current.handleDocumentPageChange(
      event.documentId,
      event.pageNumber,
    );
  });
  t.after(unsubscribe);

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  act(() => {
    hook.result.current.handleDocumentLayoutReady("backend-doc", 1);
  });
  publishedPages.length = 0;

  scroll.queueScrollOutcome("backend-doc", {
    currentPage: 4,
    emittedPage: 4,
    physicalPage: 4,
  });

  let returningRestore!: Promise<void>;
  act(() => {
    returningRestore = hook.result.current.restoreDocumentPage(
      "backend-doc",
      4,
    );
  });
  await act(async () => {
    await returningRestore;
  });
  assert.deepEqual(publishedPages, [4]);

  scroll.queueScrollOutcome("backend-doc", {
    currentPage: 7,
    emittedPage: 7,
    error: new Error("error after page event"),
    physicalPage: 7,
  });

  let throwingRestore!: Promise<void>;
  act(() => {
    throwingRestore = hook.result.current.restoreDocumentPage("backend-doc", 7);
  });
  await act(async () => {
    await assert.doesNotReject(throwingRestore);
  });

  assert.deepEqual(publishedPages, [4, 7]);
  assert.equal(scroll.getCurrentPage("backend-doc"), 7);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 7);
});

test("an older same-document attempt cannot settle its replacement target", async () => {
  const scroll = createScrollHarness();
  const publishedPages: number[] = [];
  const scrollRef = { current: scroll.scroll };
  const hook = renderHook(() =>
    usePageRestoreWorkaround({
      isDocumentOpen: () => true,
      scrollRef,
      setDocumentCurrentPage: (_documentId, pageNumber) => {
        publishedPages.push(pageNumber);
      },
    }),
  );
  let replacementRestore!: Promise<void>;

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  act(() => {
    hook.result.current.handleDocumentLayoutReady("backend-doc", 1);
  });
  scroll.queueScrollOutcome("backend-doc", {
    currentPage: 4,
    error: new Error("obsolete attempt failed"),
    onAttempt: () => {
      replacementRestore = hook.result.current.restoreDocumentPage(
        "backend-doc",
        9,
      );
    },
    physicalPage: 4,
  });

  let obsoleteRestore!: Promise<void>;
  act(() => {
    obsoleteRestore = hook.result.current.restoreDocumentPage("backend-doc", 4);
  });
  await waitFor(() => assert.ok(replacementRestore));
  await act(async () => {
    await obsoleteRestore;
    await replacementRestore;
  });

  assert.deepEqual(publishedPages, [1, 9]);
  assert.equal(scroll.getCurrentPage("backend-doc"), 9);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 9);
});

test("PDF adapter replaces a cold pending restore with the newest page", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  let firstOpen!: Promise<void>;
  act(() => {
    firstOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 5 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => {
      assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
        "backend-doc",
      ]);
    });
  });

  let replacementOpen!: Promise<void>;
  act(() => {
    replacementOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 9 },
    );
  });

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  await act(async () => {
    await firstOpen;
    await replacementOpen;
  });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      9,
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "backend-doc" && call.pageNumber === 9,
    ),
    true,
  );
});

test("API and project reset makes an outstanding restore inert and permits replacement convergence", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const initialManager = createStatefulDocumentManager();
  const replacementManager = createStatefulDocumentManager();
  const harness = renderLiveAdapterHarness({
    docManager: initialManager,
    scroll: scroll.scroll,
  });

  let obsoleteOpen!: Promise<void>;
  act(() => {
    obsoleteOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("obsolete-doc"),
      { initialPageNumber: 5 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => {
      assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
        "obsolete-doc",
      ]);
      assert.equal(
        harness.adapter.snapshot.currentPageByDocument["obsolete-doc"],
        undefined,
      );
      assert.equal(scroll.scrollCalls.length > 0, true);
    });
  });

  harness.rerender({
    apiUrl: "http://replacement-api.test",
    projectId: "project-2",
  });
  await act(async () => obsoleteOpen);
  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, []);
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["obsolete-doc"],
      undefined,
    );
  });

  let replacementOpen!: Promise<void>;
  act(() => {
    replacementOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("replacement-doc"),
      { initialPageNumber: 8 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady(replacementManager);
    await waitFor(() => {
      assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
        "replacement-doc",
      ]);
      assert.equal(
        harness.adapter.snapshot.currentPageByDocument["replacement-doc"],
        undefined,
      );
      assert.equal(scroll.getPhysicalPage("replacement-doc"), 1);
    });
  });

  scroll.triggerLayoutReady({
    documentId: "replacement-doc",
    pageNumber: 1,
  });
  await act(async () => replacementOpen);

  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
    "replacement-doc",
  ]);
  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["replacement-doc"],
    8,
  );
  assert.equal(scroll.getCurrentPage("replacement-doc"), 8);
  assert.equal(scroll.getPhysicalPage("replacement-doc"), 8);
});
