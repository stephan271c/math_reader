import assert from "node:assert/strict";
import { test } from "node:test";

import {
  readViewerCapabilities,
  taskToPromise,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";

const documentManager: DocumentManagerCapability = {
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
};

const annotation: AnnotationCapability = {
  forDocument: () => ({
    createAnnotation: () => ({}),
  }),
};

const exportApi: ExportCapability = {
  saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
};

function plugin(capability: unknown): { provides: () => unknown } {
  return {
    provides: () => capability,
  };
}

function registry(
  plugins: Record<string, { provides?: () => unknown } | null>,
): PluginRegistry {
  return {
    getPlugin: (name) => plugins[name],
  };
}

test("taskToPromise unwraps EmbedPDF toPromise tasks", async () => {
  await assert.doesNotReject(async () => {
    const value = await taskToPromise({
      toPromise: async () => "done",
    });
    assert.equal(value, "done");
  });
});

test("taskToPromise unwraps EmbedPDF wait tasks", async () => {
  const value = await taskToPromise({
    wait: (resolve) => resolve(42),
  });

  assert.equal(value, 42);
});

test("taskToPromise accepts plain values and promises", async () => {
  assert.equal(await taskToPromise("plain"), "plain");
  assert.equal(await taskToPromise(Promise.resolve("promise")), "promise");
});

test("readViewerCapabilities reports missing document manager", () => {
  assert.deepEqual(readViewerCapabilities(registry({})), {
    ok: false,
    reason: "missing-document-manager",
  });
});

test("readViewerCapabilities returns null for absent optional capabilities", () => {
  const result = readViewerCapabilities(
    registry({
      "document-manager": plugin(documentManager),
    }),
  );

  assert.ok(result.ok);
  assert.equal(result.capabilities.documentManager, documentManager);
  assert.equal(result.capabilities.selection, null);
  assert.equal(result.capabilities.annotation, null);
  assert.equal(result.capabilities.scroll, null);
  assert.equal(result.capabilities.viewport, null);
  assert.equal(result.capabilities.exportApi, null);
  assert.equal(result.capabilities.annotationAutosave, null);
});

test("readViewerCapabilities returns null for plugins without provides", () => {
  const result = readViewerCapabilities(
    registry({
      "document-manager": plugin(documentManager),
      annotation: {},
      export: {},
      scroll: {},
      selection: {},
      viewport: {},
    }),
  );

  assert.ok(result.ok);
  assert.equal(result.capabilities.selection, null);
  assert.equal(result.capabilities.annotation, null);
  assert.equal(result.capabilities.scroll, null);
  assert.equal(result.capabilities.viewport, null);
  assert.equal(result.capabilities.exportApi, null);
  assert.equal(result.capabilities.annotationAutosave, null);
});

test("readViewerCapabilities exposes annotation autosave only when annotation and export are present", () => {
  const annotationOnly = readViewerCapabilities(
    registry({
      "document-manager": plugin(documentManager),
      annotation: plugin(annotation),
    }),
  );
  assert.ok(annotationOnly.ok);
  assert.equal(annotationOnly.capabilities.annotation, annotation);
  assert.equal(annotationOnly.capabilities.exportApi, null);
  assert.equal(annotationOnly.capabilities.annotationAutosave, null);

  const exportOnly = readViewerCapabilities(
    registry({
      "document-manager": plugin(documentManager),
      export: plugin(exportApi),
    }),
  );
  assert.ok(exportOnly.ok);
  assert.equal(exportOnly.capabilities.annotation, null);
  assert.equal(exportOnly.capabilities.exportApi, exportApi);
  assert.equal(exportOnly.capabilities.annotationAutosave, null);

  const both = readViewerCapabilities(
    registry({
      "document-manager": plugin(documentManager),
      annotation: plugin(annotation),
      export: plugin(exportApi),
    }),
  );
  assert.ok(both.ok);
  assert.deepEqual(both.capabilities.annotationAutosave, {
    annotation,
    exportApi,
  });
});
