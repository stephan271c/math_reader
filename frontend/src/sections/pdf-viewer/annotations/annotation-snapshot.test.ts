import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ANNOTATION_SNAPSHOT_LIMITS,
  assertBoundedAnnotationSnapshot,
  persistedAnnotationFromViewer,
  viewerAnnotationFromPersisted,
  type PersistedAnnotation,
} from "./annotation-snapshot";

const rect = {
  origin: { x: 1, y: 2 },
  size: { height: 4, width: 3 },
};

test("native annotation fields and dates round-trip without a subtype allowlist", () => {
  const created = new Date("2026-08-03T12:34:56.789Z");
  const persisted = persistedAnnotationFromViewer({
    annotation: {
      created,
      custom: { applicationValue: "kept" },
      field: { options: [{ label: "one", value: "1" }] },
      id: "widget-1",
      pageIndex: 2,
      rect,
      type: 20,
    } as never,
  });
  assert.ok(persisted);
  assert.deepEqual(persisted.annotation, {
    created: "2026-08-03T12:34:56.789Z",
    custom: { applicationValue: "kept" },
    field: { options: [{ label: "one", value: "1" }] },
    id: "widget-1",
    pageIndex: 2,
    rect,
    type: 20,
  });
  assert.deepEqual(viewerAnnotationFromPersisted(persisted).annotation, {
    created,
    custom: { applicationValue: "kept" },
    field: { options: [{ label: "one", value: "1" }] },
    id: "widget-1",
    pageIndex: 2,
    rect,
    type: 20,
  });
});

test("transient annotations are excluded at the native transfer boundary", () => {
  assert.equal(
    persistedAnnotationFromViewer({
      annotation: {
        custom: { transient: true },
        id: "citation",
        pageIndex: 0,
        rect,
        type: 9,
      } as never,
    }),
    null,
  );
});

test("PDF stamp appearance bytes and MIME type round-trip exactly", () => {
  const data = new TextEncoder().encode("%PDF-1.7 exact appearance").buffer;
  const persisted = persistedAnnotationFromViewer({
    annotation: { id: "stamp", pageIndex: 0, rect, type: 13 } as never,
    ctx: { data, mimeType: "application/pdf" },
  });
  assert.ok(persisted?.appearance?.data_base64);
  assert.equal(persisted.appearance.mime_type, "application/pdf");
  const restored = viewerAnnotationFromPersisted(persisted);
  assert.deepEqual(
    new Uint8Array((restored.ctx as { data: ArrayBuffer }).data),
    new Uint8Array(data),
  );
  assert.equal(
    (restored.ctx as { mimeType?: string }).mimeType,
    "application/pdf",
  );
});

function item(id: string): PersistedAnnotation {
  return {
    annotation: { id, pageIndex: 0, rect, type: 9 },
  } as PersistedAnnotation;
}

test("narrow snapshot checks protect count, identity, tombstones, and base64 bytes", () => {
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [],
        deleted_annotation_ids: Array.from(
          { length: ANNOTATION_SNAPSHOT_LIMITS.maxAnnotations + 1 },
          (_, index) => `id-${index}`,
        ),
        version: 1,
      }),
    /count limit/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [item("duplicate"), item("duplicate")],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /duplicate id/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [item("overlap")],
        deleted_annotation_ids: ["overlap"],
        version: 1,
      }),
    /disjoint/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            annotation: { id: "stamp", pageIndex: 0, rect, type: 13 },
            appearance: {
              data_base64: "not base64!",
              mime_type: "application/pdf",
            },
          } as PersistedAnnotation,
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /base64/,
  );
});
