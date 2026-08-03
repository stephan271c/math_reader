import { getImageMetadata, type PdfAnnotationObject } from "@embedpdf/models";
import type { AnnotationTransferItem } from "@embedpdf/plugin-annotation";

import type {
  DocumentAnnotationSnapshot,
  DocumentAnnotationsRead,
  DocumentAnnotationTransferItem,
} from "@/lib/api-client/types.gen";

export type PersistedAnnotation = DocumentAnnotationTransferItem;
export type AnnotationSnapshot = DocumentAnnotationSnapshot;
export type AnnotationSnapshotRead = DocumentAnnotationsRead;

export const ANNOTATION_SNAPSHOT_LIMITS = {
  maxAnnotations: 1_000,
  maxAppearanceBytes: 8 * 1024 * 1024,
  maxBytes: 12 * 1024 * 1024,
  maxIdLength: 256,
} as const;

const supportedAppearanceMimeTypes = new Set([
  "application/pdf",
  "image/jpeg",
  "image/png",
]);

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function encodeBase64(data: ArrayBuffer): string {
  const bytes = new Uint8Array(data);
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(
      ...bytes.subarray(offset, offset + chunkSize),
    );
  }
  return btoa(binary);
}

function decodeBase64(dataBase64: string): ArrayBuffer {
  let binary: string;
  try {
    binary = atob(dataBase64);
  } catch {
    throw new Error("Annotation appearance data must be valid base64.");
  }
  if (btoa(binary) !== dataBase64) {
    throw new Error("Annotation appearance data must be canonical base64.");
  }
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  return bytes.buffer;
}

function jsonSafeAnnotation(
  annotation: PdfAnnotationObject,
): Record<string, unknown> {
  const serialized = JSON.stringify(annotation);
  if (serialized === undefined) {
    throw new Error("Annotation data is not JSON serializable.");
  }
  const value = JSON.parse(serialized) as unknown;
  const item = record(value);
  if (!item) throw new Error("Annotation data must be an object.");
  return item;
}

function restoreAnnotationDates(
  annotation: Readonly<Record<string, unknown>>,
): PdfAnnotationObject {
  const restored = structuredClone(annotation) as Record<string, unknown>;
  for (const key of ["created", "modified"] as const) {
    const value = restored[key];
    if (typeof value !== "string") continue;
    const parsed = new Date(value);
    if (Number.isNaN(parsed.getTime())) {
      throw new Error(`Annotation ${key} must be a valid timestamp.`);
    }
    restored[key] = parsed;
  }
  return restored as unknown as PdfAnnotationObject;
}

export function persistedAnnotationId(item: PersistedAnnotation): string {
  const id = item.annotation.id;
  if (typeof id !== "string" || !id) {
    throw new Error("Annotation transfer item is missing a stable id.");
  }
  return id;
}

export function persistedAnnotationFromViewer(
  item: AnnotationTransferItem,
): PersistedAnnotation | null {
  const custom = record(item.annotation.custom);
  if (custom?.transient === true) return null;

  const annotation = jsonSafeAnnotation(item.annotation);
  const id = annotation.id;
  if (typeof id !== "string" || !id) {
    throw new Error("Annotation transfer item is missing a stable id.");
  }

  if (!item.ctx) {
    if (annotation.type === 13) {
      throw new Error("Stamp annotation export is missing appearance data.");
    }
    return { annotation } as PersistedAnnotation;
  }
  if (!("data" in item.ctx) || !(item.ctx.data instanceof ArrayBuffer)) {
    throw new Error(
      "Annotation export returned an unsupported binary context.",
    );
  }
  const metadata = getImageMetadata(item.ctx.data);
  if (!metadata) {
    throw new Error("Annotation appearance uses an unsupported binary format.");
  }
  const mimeType = item.ctx.mimeType ?? metadata.mimeType;
  if (
    !supportedAppearanceMimeTypes.has(mimeType) ||
    mimeType !== metadata.mimeType
  ) {
    throw new Error("Annotation appearance MIME type does not match its data.");
  }
  return {
    annotation,
    appearance: {
      data_base64: encodeBase64(item.ctx.data),
      mime_type: mimeType,
    },
  } as PersistedAnnotation;
}

export function viewerAnnotationFromPersisted(
  item: PersistedAnnotation,
): AnnotationTransferItem {
  const annotation = restoreAnnotationDates(item.annotation);
  if (!item.appearance) return { annotation };
  const data = decodeBase64(item.appearance.data_base64);
  const metadata = getImageMetadata(data);
  if (!metadata || metadata.mimeType !== item.appearance.mime_type) {
    throw new Error("Annotation appearance MIME type does not match its data.");
  }
  return {
    annotation,
    ctx: { data, mimeType: item.appearance.mime_type },
  };
}

export function assertBoundedAnnotationSnapshot(
  snapshot: AnnotationSnapshot,
): AnnotationSnapshot {
  const raw = record(snapshot);
  if (
    !raw ||
    snapshot.version !== 1 ||
    !Array.isArray(snapshot.annotations) ||
    !Array.isArray(snapshot.deleted_annotation_ids)
  ) {
    throw new Error("Annotation snapshot has an unsupported shape or version.");
  }
  const { maxAnnotations, maxAppearanceBytes, maxBytes, maxIdLength } =
    ANNOTATION_SNAPSHOT_LIMITS;
  if (
    snapshot.annotations.length + snapshot.deleted_annotation_ids.length >
    maxAnnotations
  ) {
    throw new Error("Annotation snapshot exceeds the annotation count limit.");
  }

  const annotationIds = new Set<string>();
  let appearanceBytes = 0;
  for (const item of snapshot.annotations) {
    const id = persistedAnnotationId(item);
    if (id.length > maxIdLength || annotationIds.has(id)) {
      throw new Error(
        "Annotation snapshot contains an invalid or duplicate id.",
      );
    }
    annotationIds.add(id);
    if (item.appearance) {
      if (!supportedAppearanceMimeTypes.has(item.appearance.mime_type)) {
        throw new Error("Annotation appearance MIME type is unsupported.");
      }
      appearanceBytes += decodeBase64(item.appearance.data_base64).byteLength;
      if (appearanceBytes > maxAppearanceBytes) {
        throw new Error(
          "Annotation appearances exceed the aggregate byte limit.",
        );
      }
    }
  }

  const deletedIds = new Set<string>();
  for (const id of snapshot.deleted_annotation_ids) {
    if (
      typeof id !== "string" ||
      !id ||
      id.length > maxIdLength ||
      deletedIds.has(id)
    ) {
      throw new Error(
        "Annotation snapshot contains an invalid or duplicate deleted id.",
      );
    }
    deletedIds.add(id);
  }
  if ([...deletedIds].some((id) => annotationIds.has(id))) {
    throw new Error("Annotation upserts and tombstones must be disjoint.");
  }
  if (
    new TextEncoder().encode(JSON.stringify(snapshot)).byteLength > maxBytes
  ) {
    throw new Error("Annotation snapshot exceeds the supported byte size.");
  }
  return snapshot;
}

export function emptyAnnotationSnapshot(): AnnotationSnapshot {
  return { annotations: [], deleted_annotation_ids: [], version: 1 };
}
