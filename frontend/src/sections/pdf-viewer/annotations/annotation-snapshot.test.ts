import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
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

function pdfAppearanceItem(
  id: string,
  appearanceByteLength: number,
): PersistedAnnotation {
  const appearance = Buffer.alloc(appearanceByteLength);
  appearance.write("%PDF-1.7\n");
  return {
    annotation: { id, pageIndex: 0, rect, type: 13 },
    appearance: {
      data_base64: appearance.toString("base64"),
      mime_type: "application/pdf",
    },
  } as PersistedAnnotation;
}

function jsonByteLength(value: unknown): number {
  return new TextEncoder().encode(JSON.stringify(value)).byteLength;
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

test("stamp exports require supported appearance bytes and matching MIME", () => {
  const stamp = { id: "stamp", pageIndex: 0, rect, type: 13 } as never;
  assert.throws(
    () => persistedAnnotationFromViewer({ annotation: stamp }),
    /missing appearance data/,
  );
  const pdfData = new TextEncoder().encode("%PDF-1.7 appearance").buffer;
  assert.throws(
    () =>
      persistedAnnotationFromViewer({
        annotation: stamp,
        ctx: {
          data: pdfData,
          mimeType: "application/octet-stream" as never,
        },
      }),
    /MIME type does not match/,
  );
  assert.throws(
    () =>
      persistedAnnotationFromViewer({
        annotation: stamp,
        ctx: { data: pdfData, mimeType: "image/png" },
      }),
    /MIME type does not match/,
  );
  assert.throws(
    () =>
      viewerAnnotationFromPersisted({
        annotation: stamp,
        appearance: {
          data_base64: Buffer.from("%PDF-1.7 appearance").toString("base64"),
          mime_type: "image/png",
        },
      } as PersistedAnnotation),
    /MIME type does not match/,
  );
});

test("snapshot shape, ID, and tombstone boundaries are explicit", () => {
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [],
        deleted_annotation_ids: [],
        version: 2,
      } as never),
    /unsupported shape or version/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: "not-an-array",
        deleted_annotation_ids: [],
        version: 1,
      } as never),
    /unsupported shape or version/,
  );
  const maximumId = "i".repeat(ANNOTATION_SNAPSHOT_LIMITS.maxIdLength);
  assert.equal(
    assertBoundedAnnotationSnapshot({
      annotations: [item(maximumId)],
      deleted_annotation_ids: [],
      version: 1,
    }).annotations[0]?.annotation.id,
    maximumId,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [item(`${maximumId}x`)],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /invalid or duplicate id/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [],
        deleted_annotation_ids: ["removed", "removed"],
        version: 1,
      }),
    /duplicate deleted id/,
  );
});

test("snapshot aggregate appearance and JSON byte limits are enforced", () => {
  const halfAppearanceLimit = ANNOTATION_SNAPSHOT_LIMITS.maxAppearanceBytes / 2;
  const exactLimitAppearances = [
    pdfAppearanceItem("exact-limit-a", halfAppearanceLimit),
    pdfAppearanceItem("exact-limit-b", halfAppearanceLimit),
  ];
  const exactLimitAppearanceBytes = exactLimitAppearances.map((annotation) =>
    Buffer.from(annotation.appearance!.data_base64, "base64"),
  );
  assert.ok(
    exactLimitAppearanceBytes.every(
      (appearance) =>
        appearance.byteLength < ANNOTATION_SNAPSHOT_LIMITS.maxAppearanceBytes,
    ),
  );
  assert.equal(
    exactLimitAppearanceBytes.reduce(
      (total, appearance) => total + appearance.byteLength,
      0,
    ),
    ANNOTATION_SNAPSHOT_LIMITS.maxAppearanceBytes,
  );
  assert.doesNotThrow(() =>
    assertBoundedAnnotationSnapshot({
      annotations: exactLimitAppearances,
      deleted_annotation_ids: [],
      version: 1,
    }),
  );

  const overLimitAppearances = [
    pdfAppearanceItem("over-limit-a", halfAppearanceLimit),
    pdfAppearanceItem("over-limit-b", halfAppearanceLimit + 1),
  ];
  const overLimitAppearanceBytes = overLimitAppearances.map((annotation) =>
    Buffer.from(annotation.appearance!.data_base64, "base64"),
  );
  assert.ok(
    overLimitAppearanceBytes.every(
      (appearance) =>
        appearance.byteLength < ANNOTATION_SNAPSHOT_LIMITS.maxAppearanceBytes,
    ),
  );
  assert.equal(
    overLimitAppearanceBytes.reduce(
      (total, appearance) => total + appearance.byteLength,
      0,
    ),
    ANNOTATION_SNAPSHOT_LIMITS.maxAppearanceBytes + 1,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: overLimitAppearances,
        deleted_annotation_ids: [],
        version: 1,
      }),
    /aggregate byte limit/,
  );

  const annotationWithContents = (id: string, contents: string) => {
    const annotation = item(id) as PersistedAnnotation & {
      annotation: PersistedAnnotation["annotation"] & { contents: string };
    };
    annotation.annotation.contents = contents;
    return annotation;
  };
  const jsonSkeleton = {
    annotations: [
      annotationWithContents("aggregate-json-a", ""),
      annotationWithContents("aggregate-json-b", ""),
    ],
    deleted_annotation_ids: [],
    version: 1 as const,
  };
  const multibyteCharacterBytes = jsonByteLength("é") - jsonByteLength("");
  const contentsLength =
    Math.floor(
      (ANNOTATION_SNAPSHOT_LIMITS.maxBytes - jsonByteLength(jsonSkeleton)) /
        (2 * multibyteCharacterBytes),
    ) + 1;
  const aggregateJsonSnapshot = {
    ...jsonSkeleton,
    annotations: [
      annotationWithContents("aggregate-json-a", "é".repeat(contentsLength)),
      annotationWithContents("aggregate-json-b", "é".repeat(contentsLength)),
    ],
  };
  assert.ok(
    aggregateJsonSnapshot.annotations.every(
      (annotation) =>
        jsonByteLength(annotation) < ANNOTATION_SNAPSHOT_LIMITS.maxBytes,
    ),
  );
  assert.ok(
    jsonByteLength(aggregateJsonSnapshot) > ANNOTATION_SNAPSHOT_LIMITS.maxBytes,
  );
  assert.throws(
    () => assertBoundedAnnotationSnapshot(aggregateJsonSnapshot),
    /supported byte size/,
  );
});
