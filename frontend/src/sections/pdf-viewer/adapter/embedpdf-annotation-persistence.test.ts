import assert from "node:assert/strict";
import { test } from "node:test";
import type { PdfAnnotationObject } from "@embedpdf/models";

import {
  emptyAnnotationSnapshot,
  viewerAnnotationFromPersisted,
  type PersistedAnnotation,
} from "../annotations/annotation-snapshot";
import type { AnnotationCapability } from "./embedpdf-capabilities";
import {
  createEmbedPdfAnnotationAutosaveHandle,
  type SourceAnnotationBaselines,
} from "./embedpdf-annotation-persistence";

const rect = { origin: { x: 1, y: 2 }, size: { height: 4, width: 3 } };
const sourceMarkup = {
  id: "source-markup",
  opacity: 0.5,
  pageIndex: 0,
  rect,
  segmentRects: [rect],
  type: 9,
} as PdfAnnotationObject;
const sourceLink = {
  id: "source-link",
  pageIndex: 0,
  rect,
  target: undefined,
  type: 2,
} as PdfAnnotationObject;
const transient = {
  custom: { transient: true },
  id: "citation-highlight",
  opacity: 0.3,
  pageIndex: 0,
  rect,
  segmentRects: [rect],
  type: 9,
} as PdfAnnotationObject;
const appUpsert: PersistedAnnotation = {
  id: "app-ink",
  ink_list: [{ points: [{ x: 2, y: 3 }] }],
  opacity: 1,
  page_index: 0,
  rect,
  stroke_color: "#000000",
  stroke_width: 2,
  type: 15,
};

function annotationHarness() {
  const visible = new Map(
    structuredClone([sourceMarkup, sourceLink, transient]).map((annotation) => [
      annotation.id,
      annotation,
    ]),
  );
  const imports: string[] = [];
  const deletes: string[] = [];
  const updates: string[] = [];
  const capability: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      deleteAnnotation: (_pageIndex, id) => {
        deletes.push(id);
        visible.delete(id);
      },
      getAnnotations: () =>
        [...visible.values()].map((object) => ({
          commitState: "synced",
          object,
        })),
      importAnnotations: (items) => {
        for (const { annotation } of items) {
          imports.push(annotation.id);
          visible.set(annotation.id, annotation);
        }
      },
      updateAnnotation: (_pageIndex, id, patch) => {
        updates.push(id);
        visible.set(id, {
          ...visible.get(id),
          ...patch,
        } as PdfAnnotationObject);
      },
    }),
  };
  const baselines: SourceAnnotationBaselines = new Map();
  const handle = createEmbedPdfAnnotationAutosaveHandle(capability, baselines);
  return { deletes, handle, imports, updates, visible };
}

test("materialized overlay preserves source identity, applies tombstones, and canonical empty fully restores", async () => {
  const state = annotationHarness();
  state.handle.captureSourceAnnotations("viewer");
  await state.handle.applySnapshot("viewer", {
    annotations: [appUpsert],
    deleted_annotation_ids: ["source-link"],
    version: 1,
  });

  assert.deepEqual([...state.visible.keys()].sort(), [
    "app-ink",
    "citation-highlight",
    "source-markup",
  ]);
  assert.deepEqual(state.imports, ["app-ink"]);
  assert.equal(state.updates.filter((id) => id === "source-markup").length, 0);

  await state.handle.applySnapshot("viewer", emptyAnnotationSnapshot());
  assert.deepEqual([...state.visible.keys()].sort(), [
    "citation-highlight",
    "source-link",
    "source-markup",
  ]);
  assert.deepEqual(state.visible.get("source-link"), sourceLink);
  assert.ok(state.deletes.includes("app-ink"));
  assert.deepEqual(
    await state.handle.serializeSnapshot("viewer"),
    emptyAnnotationSnapshot(),
  );
});

test("deleting a new application annotation removes its upsert without a source tombstone", async () => {
  const state = annotationHarness();
  state.handle.captureSourceAnnotations("viewer");
  state.visible.set("app-ink", viewerAnnotationFromPersisted(appUpsert));
  await state.handle.applySnapshot("viewer", emptyAnnotationSnapshot());
  assert.ok(state.deletes.includes("app-ink"));

  const snapshot = await state.handle.serializeSnapshot("viewer");
  assert.equal(
    snapshot.annotations.some(({ id }) => id === "app-ink"),
    false,
  );
  assert.equal(snapshot.deleted_annotation_ids.includes("app-ink"), false);
});

test("baseline restore is insulated from in-place viewer mutation", async () => {
  const state = annotationHarness();
  state.handle.captureSourceAnnotations("viewer");
  Object.assign(state.visible.get("source-markup")!, { contents: "mutated" });
  await state.handle.applySnapshot("viewer", emptyAnnotationSnapshot());
  assert.equal(state.visible.get("source-markup")?.contents, undefined);
});

test("canonical replacement clears optional fields omitted by a newer snapshot", async () => {
  const state = annotationHarness();
  state.handle.captureSourceAnnotations("viewer");
  const sourceUpsert: PersistedAnnotation = {
    contents: "stale contents",
    id: "source-markup",
    opacity: 0.5,
    page_index: 0,
    rect,
    segment_rects: [rect],
    type: 9,
  };
  await state.handle.applySnapshot("viewer", {
    annotations: [sourceUpsert],
    deleted_annotation_ids: [],
    version: 1,
  });
  assert.equal(state.visible.get("source-markup")?.contents, "stale contents");

  const { contents: _removed, ...withoutContents } = sourceUpsert;
  await state.handle.applySnapshot("viewer", {
    annotations: [withoutContents],
    deleted_annotation_ids: [],
    version: 1,
  });
  assert.equal(state.visible.get("source-markup")?.contents, undefined);
});
