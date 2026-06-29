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

function fileBackedBy(buffer: ArrayBuffer, beforeResolve?: () => void): File {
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
  hasPreview?: (viewerDocumentId: string) => boolean;
  removeClosedViewerDocument?: (viewerDocumentId: string) => void;
  syncFromManager?: () => void;
  viewerDocumentsRef?: ReturnType<typeof createRef<ViewerState["documents"]>>;
}): {
  adapter: LocalUploadAdapterPort;
  previewCalls: Array<{
    fileName: string;
    openDocumentIds: string[];
    viewerDocumentId: string;
  }>;
} {
  let adapter!: LocalUploadAdapterPort;
  const previewCalls: Array<{
    fileName: string;
    openDocumentIds: string[];
    viewerDocumentId: string;
  }> = [];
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
      hasPreview: options.hasPreview ?? (() => true),
      isAdapterGenerationCurrent: (generation) =>
        generation === currentGeneration(),
      openLocalPreviewDocument: (input) => {
        previewCalls.push(input);
      },
      removeClosedViewerDocument:
        options.removeClosedViewerDocument ?? (() => {}),
      syncFromManager: options.syncFromManager ?? (() => {}),
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));
  return { adapter, previewCalls };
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
  const { adapter, previewCalls } = renderAdapterHarness({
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

  const opened = await adapter.openPreview({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(opened, true);
  assert.deepEqual(previewCalls, [
    {
      fileName: "Local.pdf",
      openDocumentIds: ["viewer-temp"],
      viewerDocumentId: "viewer-temp",
    },
  ]);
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

test("local upload adapter cleans preview artifacts when stale before viewer open", async () => {
  let generation = 1;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const openCalls: unknown[] = [];
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const { adapter, previewCalls } = renderAdapterHarness({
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
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreview({
    file: fileBackedBy(buffer, () => {
      generation = 2;
    }),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.deepEqual(previewCalls, [
    {
      fileName: "Local.pdf",
      openDocumentIds: ["viewer-temp"],
      viewerDocumentId: "viewer-temp",
    },
  ]);
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(openCalls, []);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(syncEvents, []);
});

test("local upload adapter cleans preview artifacts when stale after viewer open", async () => {
  let generation = 1;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const closedDocumentIds: string[] = [];
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const { adapter } = renderAdapterHarness({
    bufferCacheRef,
    currentGeneration: () => generation,
    docManagerRef: createRef(
      createDocumentManager({
        closeDocument: (documentId) => {
          closedDocumentIds.push(documentId);
          return { toPromise: async () => undefined };
        },
        isDocumentOpen: (documentId) => documentId === "viewer-temp",
        openDocumentBuffer: () => ({
          toPromise: async () => {
            generation = 2;
          },
        }),
      }),
    ),
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreview({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(closedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(syncEvents, []);
});

test("local upload adapter returns false when preview is dismissed during file buffering", async () => {
  let previewLive = true;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const openCalls: unknown[] = [];
  const removedDocumentIds: string[] = [];
  const { adapter } = renderAdapterHarness({
    bufferCacheRef,
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: (openOptions) => {
          openCalls.push(openOptions);
          return { toPromise: async () => undefined };
        },
      }),
    ),
    hasPreview: () => previewLive,
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
  });

  const opened = await adapter.openPreview({
    file: fileBackedBy(buffer, () => {
      previewLive = false;
    }),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(openCalls, []);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
});

test("local upload adapter returns false when preview is dismissed during viewer open", async () => {
  let previewLive = true;
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const closedDocumentIds: string[] = [];
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const { adapter } = renderAdapterHarness({
    bufferCacheRef,
    docManagerRef: createRef(
      createDocumentManager({
        closeDocument: (documentId) => {
          closedDocumentIds.push(documentId);
          return { toPromise: async () => undefined };
        },
        isDocumentOpen: (documentId) => documentId === "viewer-temp",
        openDocumentBuffer: () => ({
          toPromise: async () => {
            previewLive = false;
          },
        }),
      }),
    ),
    hasPreview: () => previewLive,
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const opened = await adapter.openPreview({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(opened, false);
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(closedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(syncEvents, []);
});

test("local upload adapter cleans preview artifacts for viewer open failures", async () => {
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const { adapter } = renderAdapterHarness({
    bufferCacheRef,
    docManagerRef: createRef(
      createDocumentManager({
        openDocumentBuffer: () => ({
          toPromise: async () => {
            throw new Error("Viewer rejected local PDF");
          },
        }),
      }),
    ),
    removeClosedViewerDocument: (viewerDocumentId) => {
      removedDocumentIds.push(viewerDocumentId);
    },
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  await assert.rejects(
    () =>
      adapter.openPreview({
        file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
        fileName: "Local.pdf",
        openDocumentIds: ["viewer-temp"],
        tempId: "viewer-temp",
      }),
    { message: "Viewer rejected local PDF" },
  );
  assert.equal(bufferCacheRef.current.has("viewer-temp"), false);
  assert.deepEqual(removedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(syncEvents, ["sync"]);
});

test("local upload adapter reports viewer unavailable as a simple open failure", async () => {
  const { adapter } = renderAdapterHarness({
    docManagerRef: createRef(null),
  });

  await assert.rejects(
    () =>
      adapter.openPreview({
        file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
        fileName: "Local.pdf",
        openDocumentIds: ["viewer-temp"],
        tempId: "viewer-temp",
      }),
    { message: "PDF viewer is still initializing." },
  );
});

test("local upload adapter removes preview buffers and syncs after removal", () => {
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  bufferCacheRef.current.set("viewer-temp", new Uint8Array([1, 2, 3]).buffer);
  const removedDocumentIds: string[] = [];
  const syncEvents: string[] = [];
  const { adapter } = renderAdapterHarness({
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
