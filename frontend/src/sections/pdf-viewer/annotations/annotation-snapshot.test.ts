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

test("serializer produces JSON-safe snake-case durable state and drops runtime fields", () => {
  const created = new Date("2026-08-03T12:34:56.789Z");
  const modified = new Date("2026-08-03T13:34:56.789Z");
  const persisted = persistedAnnotationFromViewer({
    author: "Ada",
    created,
    custom: { runtimeHandle: new Map() },
    id: "ink-1",
    inkList: [{ points: [{ x: 1, y: 2 }] }],
    modified,
    opacity: 0.5,
    pageIndex: 2,
    rect,
    strokeColor: "#123456",
    strokeWidth: 2,
    type: 15,
  } as never);

  assert.deepEqual(persisted, {
    author: "Ada",
    created: "2026-08-03T12:34:56.789Z",
    id: "ink-1",
    ink_list: [{ points: [{ x: 1, y: 2 }] }],
    modified: "2026-08-03T13:34:56.789Z",
    opacity: 0.5,
    page_index: 2,
    rect,
    stroke_color: "#123456",
    stroke_width: 2,
    type: 15,
  });
  assert.deepEqual(viewerAnnotationFromPersisted(persisted!), {
    author: "Ada",
    created,
    id: "ink-1",
    inkList: [{ points: [{ x: 1, y: 2 }] }],
    modified,
    opacity: 0.5,
    pageIndex: 2,
    rect,
    strokeColor: "#123456",
    strokeWidth: 2,
    type: 15,
  });
});

test("timestamp metadata requires canonical bounded ISO strings", () => {
  assert.throws(
    () =>
      persistedAnnotationFromViewer({
        created: new Date(Number.NaN),
        id: "bad-date",
        pageIndex: 0,
        rect,
        type: 9,
      } as never),
    /valid Date/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            created: "2026-08-03 12:34:56Z",
            id: "bad-iso",
            page_index: 0,
            rect,
            type: 9,
          },
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /ISO timestamp/,
  );
});

test("transient annotations are filtered and stamp binary contexts are rejected", () => {
  assert.equal(
    persistedAnnotationFromViewer({
      custom: { transient: true },
      id: "citation",
      pageIndex: 0,
      rect,
      type: 9,
    }),
    null,
  );
  assert.throws(
    () =>
      persistedAnnotationFromViewer({
        id: "stamp",
        pageIndex: 0,
        rect,
        type: 13,
      }),
    /Stamp annotations cannot be saved/,
  );
});

test("text state, icon, and rotation geometry round-trip through the durable DTO", () => {
  const unrotatedRect = {
    origin: { x: 4, y: 5 },
    size: { height: 7, width: 6 },
  };
  const persisted = persistedAnnotationFromViewer({
    contents: "Review this",
    fontColor: "#123456",
    fontFamily: 0,
    fontSize: 12,
    icon: 0,
    id: "text-1",
    name: 2,
    opacity: 1,
    pageIndex: 1,
    rect,
    rotation: 45,
    state: "Accepted",
    stateModel: "Review",
    textAlign: 0,
    type: 1,
    unrotatedRect,
    verticalAlign: 0,
  } as never);
  assert.ok(persisted);
  assert.equal(persisted.state, "Accepted");
  assert.equal(persisted.state_model, "Review");
  assert.equal(persisted.name, 2);
  assert.equal(persisted.icon, 0);
  assert.deepEqual(persisted.unrotated_rect, unrotatedRect);
  assert.deepEqual(viewerAnnotationFromPersisted(persisted), {
    contents: "Review this",
    fontColor: "#123456",
    fontFamily: 0,
    fontSize: 12,
    icon: 0,
    id: "text-1",
    name: 2,
    opacity: 1,
    pageIndex: 1,
    rect,
    rotation: 45,
    state: "Accepted",
    stateModel: "Review",
    textAlign: 0,
    type: 1,
    unrotatedRect,
    verticalAlign: 0,
  });
});

test("snapshot bounds reject excessive text, geometry, count, and aggregate bytes", () => {
  const annotation: PersistedAnnotation = {
    contents: "ok",
    id: "a",
    page_index: 0,
    rect,
    type: 9,
  };
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            ...annotation,
            contents: "x".repeat(ANNOTATION_SNAPSHOT_LIMITS.maxTextLength + 1),
          },
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /text exceeds/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            ...annotation,
            vertices: Array.from(
              { length: ANNOTATION_SNAPSHOT_LIMITS.maxGeometryPoints + 1 },
              () => ({ x: 1, y: 1 }),
            ),
          },
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /(geometry exceeds|array bound)/,
  );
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
        annotations: Array.from({ length: 140 }, (_, index) => ({
          ...annotation,
          contents: "x".repeat(ANNOTATION_SNAPSHOT_LIMITS.maxTextLength),
          id: `annotation-${index}`,
        })),
        deleted_annotation_ids: [],
        version: 1,
      }),
    /byte size/,
  );
});

test("runtime snapshot validation rejects unknown application and viewer fields", () => {
  const base = {
    annotations: [],
    deleted_annotation_ids: [],
    version: 1,
  } satisfies import("./annotation-snapshot").AnnotationSnapshot;
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        ...base,
        runtime_cache: true,
      } as never),
    /unknown fields/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        ...base,
        annotations: [
          {
            custom: { transient: false },
            id: "a",
            page_index: 0,
            rect,
            type: 9,
          } as never,
        ],
      }),
    /unknown fields/,
  );
});

test("runtime validation rejects non-string tombstones and malformed nested geometry", () => {
  const annotation: PersistedAnnotation = {
    id: "line",
    line_points: {
      end: { x: 3, y: 4 },
      start: { x: 1, y: 2 },
    },
    page_index: 0,
    rect,
    type: 4,
  };
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [],
        deleted_annotation_ids: [12] as never,
        version: 1,
      }),
    /deleted id/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            ...annotation,
            line_points: {
              ...annotation.line_points!,
              start: { x: 1, y: 2, runtime: true } as never,
            },
          },
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /unknown fields/,
  );
  assert.throws(
    () =>
      assertBoundedAnnotationSnapshot({
        annotations: [
          {
            ...annotation,
            callout_line: [
              { x: 1, y: 1 },
              { x: 2, y: 2 },
              { x: 3, y: 3 },
              { x: 4, y: 4 },
            ],
          },
        ],
        deleted_annotation_ids: [],
        version: 1,
      }),
    /array bound/,
  );
});
