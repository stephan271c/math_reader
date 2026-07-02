import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import type {
  AnnotationCapability,
  DocumentManagerCapability,
  PluginRegistry,
} from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

const noop = () => {};
const noopSyncPendingSelection = async () => {};

function createDocumentManager(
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

function createRegistry(
  plugins: Record<string, { provides?: () => unknown } | null>,
): PluginRegistry {
  return {
    getPlugin: (name) => plugins[name],
  };
}

function renderAdapterHarness(options: {
  annotation?: AnnotationCapability;
  docManager: DocumentManagerCapability;
}): {
  readonly adapter: ReturnType<typeof useEmbedPdfAdapter>;
} {
  let adapter!: ReturnType<typeof useEmbedPdfAdapter>;

  function Harness() {
    adapter = useEmbedPdfAdapter({
      apiUrl: "http://api.test",
      handleAnnotationEvent: noop,
      projectId: "project-1",
      syncPendingSelection: noopSyncPendingSelection,
    });
    return null;
  }

  render(createElement(Harness));
  act(() => {
    adapter.viewerMount.onViewerReady(
      createRegistry({
        "document-manager": plugin(options.docManager),
        ...(options.annotation
          ? { annotation: plugin(options.annotation) }
          : {}),
      }),
    );
  });

  return {
    get adapter() {
      return adapter;
    },
  };
}

test("PDF adapter transient purge reports false without annotation capability", () => {
  const { adapter } = renderAdapterHarness({
    docManager: createDocumentManager(),
  });

  assert.equal(
    adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      0,
      "highlight-1",
    ),
    false,
  );
});

test("PDF adapter transient purge reports false without purge or delete API", () => {
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
    }),
  };
  const { adapter } = renderAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });

  assert.equal(
    adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      0,
      "highlight-1",
    ),
    false,
  );
});

test("PDF adapter transient purge reports success after invoking scoped purge", () => {
  const purgeCalls: Array<{
    annotationId: string;
    pageIndex: number;
  }> = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      purgeAnnotation: (pageIndex, annotationId) => {
        purgeCalls.push({ annotationId, pageIndex });
      },
    }),
  };
  const { adapter } = renderAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });

  assert.equal(
    adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      2,
      "highlight-1",
    ),
    true,
  );
  assert.deepEqual(purgeCalls, [
    { annotationId: "highlight-1", pageIndex: 2 },
  ]);
});

test("PDF adapter transient purge can fall back to scoped delete", () => {
  const deleteCalls: Array<{
    annotationId: string;
    pageIndex: number;
  }> = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      deleteAnnotation: (pageIndex, annotationId) => {
        deleteCalls.push({ annotationId, pageIndex });
      },
    }),
  };
  const { adapter } = renderAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });

  assert.equal(
    adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      3,
      "highlight-2",
    ),
    true,
  );
  assert.deepEqual(deleteCalls, [
    { annotationId: "highlight-2", pageIndex: 3 },
  ]);
});
