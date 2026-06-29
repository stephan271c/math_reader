import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToString } from "react-dom/server";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { DocumentManagerCapability } from "@/providers/pdf-viewer/embedpdf-capabilities";
import { createRef } from "@/providers/pdf-viewer-test-utils";
import { useLocalUploadAdapter } from "./use-local-upload-adapter";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";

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

function fileBackedBy(
  buffer: ArrayBuffer,
  beforeResolve?: () => void,
): File {
  return {
    arrayBuffer: async () => {
      beforeResolve?.();
      return buffer;
    },
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
}

function renderAdapterHarness(options: {
  bufferCacheRef?: ReturnType<typeof createRef<Map<string, ArrayBuffer>>>;
  currentGeneration?: () => number;
  docManagerRef?: ReturnType<
    typeof createRef<DocumentManagerCapability | null>
  >;
  removeClosedViewerDocument?: (viewerDocumentId: string) => void;
  syncFromManager?: () => void;
  viewerDocumentsRef?: ReturnType<typeof createRef<ViewerState["documents"]>>;
}): LocalUploadAdapterPort {
  let adapter!: LocalUploadAdapterPort;
  const bufferCacheRef =
    options.bufferCacheRef ?? createRef(new Map<string, ArrayBuffer>());
  const docManagerRef =
    options.docManagerRef ?? createRef<DocumentManagerCapability | null>(null);
  const currentGeneration = options.currentGeneration ?? (() => 1);
  const viewerDocumentsRef =
    options.viewerDocumentsRef ?? createRef<ViewerState["documents"]>({});

  function Harness() {
    adapter = useLocalUploadAdapter({
      bufferCacheRef,
      docManagerRef,
      getAdapterGeneration: currentGeneration,
      hasPreview: () => true,
      isAdapterGenerationCurrent: (generation) =>
        generation === currentGeneration(),
      openLocalPreviewDocument: () => {},
      removeClosedViewerDocument:
        options.removeClosedViewerDocument ?? (() => {}),
      syncFromManager: options.syncFromManager ?? (() => {}),
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));
  return adapter;
}

test("local upload adapter opens a local PDF buffer and syncs the viewer", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const syncEvents: string[] = [];
  const openCalls: Array<{
    autoActivate?: boolean;
    buffer: ArrayBuffer;
    documentId?: string;
    name: string;
  }> = [];
  const adapter = renderAdapterHarness({
    bufferCacheRef,
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: (openOptions) => {
          openCalls.push(openOptions);
          return { toPromise: async () => undefined };
        },
      }),
    ),
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreviewBuffer({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    viewerDocumentId: "viewer-temp",
  });

  assert.equal(opened, true);
  assert.equal(bufferCacheRef.current.get("viewer-temp"), buffer);
  assert.deepEqual(openCalls, [
    {
      autoActivate: true,
      buffer,
      documentId: "viewer-temp",
      name: "Local.pdf",
    },
  ]);
  assert.deepEqual(syncEvents, ["sync"]);
});

test("local upload adapter returns false for stale completion before viewer open", async () => {
  let generation = 1;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const openCalls: unknown[] = [];
  const syncEvents: string[] = [];
  const adapter = renderAdapterHarness({
    bufferCacheRef,
    currentGeneration: () => generation,
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: (openOptions) => {
          openCalls.push(openOptions);
          return { toPromise: async () => undefined };
        },
      }),
    ),
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreviewBuffer({
    file: fileBackedBy(buffer, () => {
      generation = 2;
    }),
    fileName: "Local.pdf",
    viewerDocumentId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(openCalls, []);
  assert.deepEqual(syncEvents, []);
});

test("local upload adapter returns false for stale completion after viewer open", async () => {
  let generation = 1;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const syncEvents: string[] = [];
  const adapter = renderAdapterHarness({
    currentGeneration: () => generation,
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: () => ({
          toPromise: async () => {
            generation = 2;
          },
        }),
      }),
    ),
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreviewBuffer({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    viewerDocumentId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.deepEqual(syncEvents, []);
});

test("local upload adapter throws real viewer open failures as errors", async () => {
  const adapter = renderAdapterHarness({
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: () => ({
          toPromise: async () => {
            throw new Error("Viewer rejected local PDF");
          },
        }),
      }),
    ),
  });

  await assert.rejects(
    () =>
      adapter.openPreviewBuffer({
        file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
        fileName: "Local.pdf",
        viewerDocumentId: "viewer-temp",
      }),
    { message: "Viewer rejected local PDF" },
  );
});

test("local upload adapter removes preview buffers and syncs after removal", () => {
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  bufferCacheRef.current.set("viewer-temp", new Uint8Array([1, 2, 3]).buffer);
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const adapter = renderAdapterHarness({
    bufferCacheRef,
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  adapter.removePreview("viewer-temp");

  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(syncEvents, ["sync"]);
});
