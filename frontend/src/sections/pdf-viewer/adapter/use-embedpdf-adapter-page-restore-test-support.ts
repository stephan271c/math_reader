import "@/test/dom-test-setup";

import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { act } from "@testing-library/react";

import { createStatefulDocumentManager } from "./use-embedpdf-adapter-test-utils";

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

export {
  createFirstDocumentAutoActivatingManager,
  createScrollHarness,
  ManualGuardScheduler,
};
