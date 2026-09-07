import assert from "node:assert/strict";
import { createElement, useEffect, useLayoutEffect } from "react";
import { act, render } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  EmbedPdfSelectionCapability,
  PluginRegistry,
} from "./embedpdf-capabilities";
import { waitFor } from "@/sections/pdf-viewer/test-utils";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";
import type { PdfHydrationDeadlineScheduler } from "./use-embedpdf-adapter";

const noop = () => {};
const noopSyncPendingSelection = async () => {};

export function createHydrationDeadlineScheduler() {
  const callbacks = new Set<() => void>();
  const scheduler: PdfHydrationDeadlineScheduler = {
    schedule: (callback) => {
      callbacks.add(callback);
      return () => callbacks.delete(callback);
    },
  };
  return {
    activeCount: () => callbacks.size,
    expire: () => {
      [...callbacks].forEach((callback) => callback());
    },
    scheduler,
  };
}

export function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

function plugin(capability: unknown): { provides: () => unknown } {
  return {
    provides: () => capability,
  };
}

export function createViewerRegistry({
  annotation,
  docManager,
  scroll,
  selection,
}: {
  annotation?: AnnotationCapability;
  docManager: DocumentManagerCapability;
  scroll?: ScrollCapability;
  selection?: EmbedPdfSelectionCapability;
}): PluginRegistry {
  return {
    getPlugin: (name) =>
      ({
        annotation: annotation ? plugin(annotation) : null,
        "document-manager": plugin(docManager),
        selection: selection ? plugin(selection) : null,
        scroll: scroll ? plugin(scroll) : null,
      })[name] ?? null,
  };
}

export function createStatefulDocumentManager(): DocumentManagerCapability {
  const openDocuments = new Map<string, EmbedPdfDocumentState>();
  let activeDocumentId: string | null = null;
  const openedListeners: Array<(document: EmbedPdfDocumentState) => void> = [];
  const closedListeners: Array<(documentId: string) => void> = [];

  return {
    closeDocument: (documentId) => ({
      toPromise: async () => {
        openDocuments.delete(documentId);
        if (activeDocumentId === documentId) {
          activeDocumentId = openDocuments.keys().next().value ?? null;
        }
        closedListeners.forEach((listener) => listener(documentId));
      },
    }),
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => [...openDocuments.keys()],
    getOpenDocuments: () => [...openDocuments.values()],
    isDocumentOpen: (documentId) => openDocuments.has(documentId),
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: (listener) => {
      closedListeners.push(listener);
      return () => {};
    },
    onDocumentError: () => () => {},
    onDocumentOpened: (listener) => {
      openedListeners.push(listener);
      return () => {};
    },
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: ({ autoActivate, documentId, name }) => ({
      toPromise: async () => {
        const id = documentId ?? "generated-document";
        const document = {
          id,
          name,
          status: "loaded",
          error: null,
        } satisfies EmbedPdfDocumentState;
        openDocuments.set(id, document);
        if (autoActivate) {
          activeDocumentId = id;
        }
        await Promise.resolve();
        openedListeners.forEach((listener) => listener(document));
      },
    }),
    setActiveDocument: (documentId) => {
      if (openDocuments.has(documentId)) {
        activeDocumentId = documentId;
      }
    },
  };
}

export function fileBackedBy(buffer: ArrayBuffer): File {
  return {
    arrayBuffer: async () => buffer,
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
}

function HydrationOpen({
  document,
  onOpen,
  openDocument,
}: {
  document: ProjectDocumentSummaryRead;
  onOpen: (open: Promise<void>) => void;
  openDocument: (document: ProjectDocumentSummaryRead) => Promise<void>;
}) {
  useEffect(() => {
    onOpen(openDocument(document));
  }, [document, onOpen, openDocument]);
  return null;
}

export function renderLiveAdapterHarness(options: {
  annotation?: AnnotationCapability;
  apiUrl?: string;
  docManager: DocumentManagerCapability;
  hydrationDocumentByProjectId?: Readonly<
    Record<string, ProjectDocumentSummaryRead>
  >;
  onHydrationOpen?: (open: Promise<void>) => void;
  projectId?: string;
  selection?: EmbedPdfSelectionCapability;
  handleSelectionEvent?: Parameters<
    typeof useEmbedPdfAdapter
  >[0]["handleSelectionEvent"];
  hydrationDeadline?: Parameters<
    typeof useEmbedPdfAdapter
  >[0]["hydrationDeadline"];
  scroll?: ScrollCapability;
}): {
  readonly adapter: ReturnType<typeof useEmbedPdfAdapter>;
  markViewerReady: (docManager?: DocumentManagerCapability) => void;
  rerender: (next: { apiUrl?: string; projectId?: string }) => void;
  unmount: () => void;
} {
  let adapter!: ReturnType<typeof useEmbedPdfAdapter>;
  let apiUrl = options.apiUrl ?? "http://api.test";
  let projectId = options.projectId ?? "project-1";

  function Harness(props: { apiUrl: string; projectId: string }) {
    const currentAdapter = useEmbedPdfAdapter({
      apiUrl: props.apiUrl,
      handleAnnotationEvent: noop,
      hydrationDeadline: options.hydrationDeadline,
      projectId: props.projectId,
      handleSelectionEvent:
        options.handleSelectionEvent ?? noopSyncPendingSelection,
    });
    useLayoutEffect(() => {
      adapter = currentAdapter;
    }, [currentAdapter]);
    const hydrationDocument =
      options.hydrationDocumentByProjectId?.[props.projectId];
    return hydrationDocument && options.onHydrationOpen
      ? createElement(HydrationOpen, {
          document: hydrationDocument,
          onOpen: options.onHydrationOpen,
          openDocument: currentAdapter.actions.openBackendDocument,
        })
      : null;
  }

  const view = render(createElement(Harness, { apiUrl, projectId }));
  const markViewerReady = (docManager = options.docManager) => {
    assert.equal(
      adapter.viewerMount.enabled,
      true,
      "the harness may only signal readiness for an enabled viewer mount",
    );
    adapter.viewerMount.onViewerReady(
      createViewerRegistry({
        annotation: options.annotation,
        docManager,
        scroll: options.scroll,
        selection: options.selection,
      }),
    );
  };

  return {
    get adapter() {
      return adapter;
    },
    markViewerReady,
    rerender: (next) => {
      apiUrl = next.apiUrl ?? apiUrl;
      projectId = next.projectId ?? projectId;
      act(() => {
        view.rerender(createElement(Harness, { apiUrl, projectId }));
      });
    },
    unmount: () => view.unmount(),
  };
}

export async function runAfterViewerReady<T>(
  harness: ReturnType<typeof renderLiveAdapterHarness>,
  action: () => Promise<T>,
  docManager?: DocumentManagerCapability,
): Promise<T> {
  let pending!: Promise<T>;
  act(() => {
    pending = action();
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  let result!: T;
  await act(async () => {
    harness.markViewerReady(docManager);
    result = await pending;
  });
  return result;
}

export function installPdfFetch(t: {
  after: (callback: () => void) => void;
}): void {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
}
