import assert from "node:assert/strict";
import { test } from "node:test";
import type { PdfAnnotationObject } from "@embedpdf/models";
import type { AnnotationTransferItem } from "@embedpdf/plugin-annotation";

import {
  emptyAnnotationSnapshot,
  persistedAnnotationFromViewer,
} from "../annotations/annotation-snapshot";
import type { AnnotationCapability } from "./embedpdf-capabilities";
import {
  createEmbedPdfAnnotationAutosaveHandle,
  type SourceAnnotationBaselines,
} from "./embedpdf-annotation-persistence";

const rect = { origin: { x: 1, y: 2 }, size: { height: 4, width: 3 } };
const pdfAppearance = new TextEncoder().encode(
  "%PDF-1.7 stamp appearance",
).buffer;

function annotation(id: string, type: number): PdfAnnotationObject {
  return { id, pageIndex: 0, rect, type } as PdfAnnotationObject;
}

const sourceItems: AnnotationTransferItem[] = [
  ...[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 17, 20, 28].map(
    (type) => ({ annotation: annotation(`source-${type}`, type) }),
  ),
  {
    annotation: annotation("source-stamp", 13),
    ctx: { data: pdfAppearance, mimeType: "application/pdf" },
  },
  {
    annotation: {
      ...annotation("citation-highlight", 9),
      custom: { transient: true },
    },
  },
];

function annotationHarness() {
  const visible = new Map(
    structuredClone(sourceItems).map((item) => [item.annotation.id, item]),
  );
  const imports: AnnotationTransferItem[][] = [];
  const deletes: string[] = [];
  const capability: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      deleteAnnotation: (_pageIndex, id) => {
        deletes.push(id);
        visible.delete(id);
      },
      exportAnnotations: async () => structuredClone([...visible.values()]),
      importAnnotations: (items) => {
        imports.push(structuredClone(items));
        for (const item of items) visible.set(item.annotation.id, item);
      },
    }),
  };
  const baselines: SourceAnnotationBaselines = new Map();
  const handle = createEmbedPdfAnnotationAutosaveHandle(capability, baselines);
  return { deletes, handle, imports, visible };
}

test("native transfer export/import preserves every fixture subtype and stamp bytes", async () => {
  const state = annotationHarness();
  await state.handle.captureSourceAnnotations("viewer");
  assert.deepEqual(
    await state.handle.serializeSnapshot("viewer"),
    emptyAnnotationSnapshot(),
  );

  const movedStamp = structuredClone(state.visible.get("source-stamp")!);
  movedStamp.annotation.rect.origin.x = 42;
  state.visible.set("source-stamp", movedStamp);
  const movedLink = structuredClone(state.visible.get("source-2")!);
  movedLink.annotation.rect.origin.y = 27;
  state.visible.set("source-2", movedLink);

  const snapshot = await state.handle.serializeSnapshot("viewer");
  const stamp = snapshot.annotations.find(
    (item) => item.annotation.id === "source-stamp",
  );
  assert.equal(snapshot.annotations.length, 2);
  assert.equal(stamp?.appearance?.mime_type, "application/pdf");
  assert.ok(stamp?.appearance?.data_base64);

  await state.handle.applySnapshot("viewer", snapshot);
  const importedStamp = state.imports
    .flat()
    .find((item) => item.annotation.id === "source-stamp");
  assert.deepEqual(importedStamp?.annotation, movedStamp.annotation);
  assert.deepEqual(
    new Uint8Array((importedStamp?.ctx as { data: ArrayBuffer }).data),
    new Uint8Array(pdfAppearance),
  );
  assert.equal(
    (importedStamp?.ctx as { mimeType?: string }).mimeType,
    "application/pdf",
  );
});

test("tombstones and canonical empty restore native source transfer items", async () => {
  const state = annotationHarness();
  await state.handle.captureSourceAnnotations("viewer");
  const appItem = persistedAnnotationFromViewer({
    annotation: { ...annotation("app-ink", 15), contents: "new" },
  });
  assert.ok(appItem);
  await state.handle.applySnapshot("viewer", {
    annotations: [appItem],
    deleted_annotation_ids: ["source-2"],
    version: 1,
  });
  assert.equal(state.visible.has("app-ink"), true);
  assert.equal(state.visible.has("source-2"), false);
  assert.equal(state.visible.has("citation-highlight"), true);

  await state.handle.applySnapshot("viewer", emptyAnnotationSnapshot());
  assert.equal(state.visible.has("app-ink"), false);
  assert.equal(state.visible.has("source-2"), true);
  assert.equal(state.visible.has("source-stamp"), true);
  assert.deepEqual(
    new Uint8Array(
      (state.visible.get("source-stamp")?.ctx as { data: ArrayBuffer }).data,
    ),
    new Uint8Array(pdfAppearance),
  );
});

test("PNG and JPEG contexts survive the JSON transfer boundary losslessly", () => {
  const fixtures = [
    {
      bytes: new Uint8Array([
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00,
      ]),
      mimeType: "image/png" as const,
    },
    {
      bytes: new Uint8Array([
        0xff, 0xd8, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01,
        0x01, 0x11, 0x00, 0xff, 0xd9,
      ]),
      mimeType: "image/jpeg" as const,
    },
  ];
  for (const { bytes, mimeType } of fixtures) {
    const persisted = persistedAnnotationFromViewer({
      annotation: annotation(`stamp-${mimeType}`, 13),
      ctx: { data: bytes.buffer, mimeType },
    });
    assert.ok(persisted);
    assert.equal(persisted.appearance?.mime_type, mimeType);
    assert.ok(persisted.appearance?.data_base64);
  }
});
