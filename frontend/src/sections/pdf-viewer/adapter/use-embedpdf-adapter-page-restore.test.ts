import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act, renderHook } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import { PdfWorkspaceHydrationCoordinator } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-coordinator";
import {
  createStatefulDocumentManager,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";
import { usePageRestoreWorkaround } from "./use-page-restore-workaround";

class ManualGuardScheduler {
  private nextId = 1;
  private now = 0;
  private readonly tasks = new Map<
    number,
    { callback: () => void; deadline: number }
  >();

  schedule = (callback: () => void, delayMs: number): (() => void) => {
    const id = this.nextId++;
    this.tasks.set(id, { callback, deadline: this.now + delayMs });
    return () => this.tasks.delete(id);
  };

  advance(milliseconds: number): void {
    this.now += milliseconds;
    const ready = [...this.tasks.entries()]
      .filter(([, task]) => task.deadline <= this.now)
      .sort((left, right) => left[1].deadline - right[1].deadline);
    for (const [id, task] of ready) {
      if (!this.tasks.delete(id)) continue;
      task.callback();
    }
  }

  pendingCount(): number {
    return this.tasks.size;
  }
}

type PageEvent = { documentId: string; pageNumber: number };
type ScrollOutcome = {
  currentPage?: number;
  emittedPage?: number;
  error?: unknown;
  onAttempt?: () => void;
  physicalPage?: number;
};

function createScrollHarness(): {
  failNextScroll: (documentId: string, error: unknown) => void;
  getCurrentPage: (documentId: string) => number;
  getPhysicalPage: (documentId: string) => number;
  queueScrollOutcome: (documentId: string, outcome: ScrollOutcome) => void;
  scroll: ScrollCapability;
  scrollCalls: Array<{ documentId: string; pageNumber: number }>;
  triggerLayoutReady: (event: PageEvent) => void;
  triggerPageChange: (event: PageEvent) => void;
} {
  const currentPages: Record<string, number> = {};
  const physicalPages: Record<string, number> = {};
  const layoutReadyDocuments = new Set<string>();
  const layoutReadyListeners: Array<(event: PageEvent) => void> = [];
  const pageChangeListeners: Array<(event: PageEvent) => void> = [];
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scrollOutcomes = new Map<string, ScrollOutcome[]>();
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => currentPages[documentId] ?? 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        scrollCalls.push({ documentId, pageNumber });
        const outcomes = scrollOutcomes.get(documentId);
        const outcome = outcomes?.shift();
        if (outcomes?.length === 0) {
          scrollOutcomes.delete(documentId);
        }

        if (outcome) {
          if (outcome.currentPage !== undefined) {
            currentPages[documentId] = outcome.currentPage;
          }
          if (outcome.physicalPage !== undefined) {
            physicalPages[documentId] = outcome.physicalPage;
          }
          const emittedPage = outcome.emittedPage;
          if (emittedPage !== undefined) {
            [...pageChangeListeners].forEach((listener) =>
              listener({ documentId, pageNumber: emittedPage }),
            );
          }
          outcome.onAttempt?.();
          if ("error" in outcome) {
            throw outcome.error;
          }
          return;
        }

        if (layoutReadyDocuments.has(documentId)) {
          currentPages[documentId] = pageNumber;
          physicalPages[documentId] = pageNumber;
        }
      },
    }),
    onLayoutReady: (listener: (event: PageEvent) => void) => {
      layoutReadyListeners.push(listener);
      return () => {
        const index = layoutReadyListeners.indexOf(listener);
        if (index >= 0) layoutReadyListeners.splice(index, 1);
      };
    },
    onPageChange: (listener: (event: PageEvent) => void) => {
      pageChangeListeners.push(listener);
      return () => {
        const index = pageChangeListeners.indexOf(listener);
        if (index >= 0) pageChangeListeners.splice(index, 1);
      };
    },
  } as unknown as ScrollCapability;

  return {
    failNextScroll: (documentId, error) => {
      const outcomes = scrollOutcomes.get(documentId) ?? [];
      outcomes.push({ error });
      scrollOutcomes.set(documentId, outcomes);
    },
    getCurrentPage: (documentId) => currentPages[documentId] ?? 1,
    getPhysicalPage: (documentId) => physicalPages[documentId] ?? 1,
    queueScrollOutcome: (documentId, outcome) => {
      const outcomes = scrollOutcomes.get(documentId) ?? [];
      outcomes.push(outcome);
      scrollOutcomes.set(documentId, outcomes);
    },
    scroll,
    scrollCalls,
    triggerLayoutReady: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        layoutReadyDocuments.add(event.documentId);
        [...layoutReadyListeners].forEach((listener) => listener(event));
      });
    },
    triggerPageChange: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        physicalPages[event.documentId] = event.pageNumber;
        [...pageChangeListeners].forEach((listener) => listener(event));
      });
    },
  };
}

function createFirstDocumentAutoActivatingManager(): ReturnType<
  typeof createStatefulDocumentManager
> {
  const manager = createStatefulDocumentManager();
  return {
    ...manager,
    openDocumentBuffer: (options) => {
      const task = manager.openDocumentBuffer(options);
      return {
        toPromise: async () => {
          await task.toPromise?.();
          if (!manager.getActiveDocumentId() && options.documentId) {
            manager.setActiveDocument(options.documentId);
          }
        },
      };
    },
  };
}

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

test("empty-viewer hydration opens and focuses the active PDF without background layout", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createFirstDocumentAutoActivatingManager(),
    scroll: scroll.scroll,
  });

  const failures: unknown[] = [];
  const backgroundDocument = documentFixture("saved-background");
  const activeDocument = documentFixture("saved-active");
  const coordinator = new PdfWorkspaceHydrationCoordinator({
    activateDocument: harness.adapter.actions.activateDocument,
    getViewerSnapshot: harness.adapter.selectors.getViewerSnapshot,
    openDocument: harness.adapter.actions.openBackendDocument,
    openViewerDocumentIdForBackendId: (backendDocumentId) => {
      const snapshot = harness.adapter.selectors.getViewerState();
      return (
        snapshot.openDocumentIds.find((documentId) => {
          const document = snapshot.documents[documentId];
          return (
            document?.source === "project" && document.id === backendDocumentId
          );
        }) ?? null
      );
    },
    reportFailure: (failure) => failures.push(failure),
  });
  act(() => {
    coordinator.offerDesiredState({
      kind: "target",
      targetKey: "cold-thread",
      scope: {
        apiUrl: "http://api.test",
        projectId: "project-1",
        threadId: "thread-1",
      },
      source: "thread-workspace",
      documents: [
        {
          document: backgroundDocument,
          options: { autoActivate: false, initialPageNumber: 6 },
        },
        {
          document: activeDocument,
          options: { autoActivate: false, initialPageNumber: 73 },
        },
      ],
      desiredActiveDocumentId: activeDocument.id,
    });
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => {
      assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
        "saved-background",
        "saved-active",
      ]);
      assert.equal(
        harness.adapter.snapshot.viewerState.activeDocumentId,
        "saved-active",
      );
      assert.equal(coordinator.getSnapshot().status, "reconciling");
      assert.equal(
        harness.adapter.snapshot.currentPageByDocument["saved-active"],
        undefined,
      );
      assert.equal(scroll.getCurrentPage("saved-active"), 1);
      assert.equal(scroll.getPhysicalPage("saved-active"), 1);
    });
  });

  const preLayoutScrollCount = scroll.scrollCalls.length;
  scroll.triggerLayoutReady({
    documentId: "saved-active",
    pageNumber: 1,
  });
  assert.equal(scroll.scrollCalls.length > preLayoutScrollCount, true);
  assert.equal(scroll.getPhysicalPage("saved-active"), 73);

  await waitFor(() => {
    assert.equal(coordinator.getSnapshot().status, "hydrated");
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["saved-active"],
      73,
    );
    assert.equal(scroll.getCurrentPage("saved-active"), 73);
    assert.equal(scroll.getPhysicalPage("saved-active"), 73);
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["saved-background"],
      undefined,
    );
    assert.deepEqual(failures, []);
  });
});

test("PDF adapter clears a failed background seed so later page navigation is published", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("active-doc")),
  );
  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
      { autoActivate: false, initialPageNumber: 6 },
    );
  });
  await waitFor(() =>
    assert.equal(
      scroll.scrollCalls.some(
        (call) => call.documentId === "background-doc" && call.pageNumber === 6,
      ),
      true,
    ),
  );

  scroll.failNextScroll(
    "background-doc",
    new Error("layout-backed seed failed"),
  );
  scroll.triggerLayoutReady({ documentId: "background-doc", pageNumber: 1 });
  scroll.triggerPageChange({ documentId: "background-doc", pageNumber: 3 });

  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      3,
    ),
  );
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    "active-doc",
  );
});

test("PDF adapter preserves established layout readiness after a late repeated document-open event", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const baseDocManager = createStatefulDocumentManager();
  let repeatDocumentOpened: () => void = () => {
    assert.fail("Document-open listener was not registered.");
  };
  const docManager = {
    ...baseDocManager,
    onDocumentOpened: (
      listener: Parameters<typeof baseDocManager.onDocumentOpened>[0],
    ) => {
      const unsubscribe = baseDocManager.onDocumentOpened(listener);
      repeatDocumentOpened = () =>
        listener({
          id: "backend-doc",
          name: "backend-doc.pdf",
          status: "loaded",
          error: null,
        });
      return unsubscribe;
    },
  };
  const harness = renderLiveAdapterHarness({
    docManager,
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  act(() => repeatDocumentOpened());

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 8 },
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    8,
  );
  assert.equal(scroll.getPhysicalPage("backend-doc"), 8);
});

test("PDF adapter restores an already-open backend document without activating it", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
    );
    await harness.adapter.actions.openBackendDocument(
      documentFixture("active-doc"),
    );
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
      { autoActivate: false, initialPageNumber: 6 },
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["background-doc"],
    1,
  );
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    "active-doc",
  );

  scroll.triggerLayoutReady({
    documentId: "background-doc",
    pageNumber: 1,
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      6,
    );
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "background-doc" && call.pageNumber === 6,
    ),
    true,
  );
});

test("PDF adapter restores the known page on reactivation and accepts later page one navigation", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
    ),
  );
  scroll.triggerLayoutReady({
    documentId: "background-doc",
    pageNumber: 4,
  });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    ),
  );

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("active-doc"),
    );
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    );
  });

  const scrollCallCountBeforeActivation = scroll.scrollCalls.length;
  act(() => {
    harness.adapter.actions.activateDocument("background-doc");
  });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "background-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    );
    assert.equal(
      scroll.scrollCalls.length > scrollCallCountBeforeActivation,
      true,
    );
  });

  scroll.triggerPageChange({
    documentId: "background-doc",
    pageNumber: 1,
  });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      1,
    ),
  );
});

test("PDF adapter ignores late page reports for closed backend documents", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 4 });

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
      4,
    );
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument("backend-doc");
  });
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 9 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.openDocumentIds.includes(
        "backend-doc",
      ),
      false,
    );
    assert.equal(
      harness.adapter.snapshot.viewerState.documents["backend-doc"],
      undefined,
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      undefined,
    );
  });
});
