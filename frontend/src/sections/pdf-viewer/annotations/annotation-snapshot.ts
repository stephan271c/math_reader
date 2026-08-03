import type { PdfAnnotationObject } from "@embedpdf/models";

export type AnnotationPoint = Readonly<{ x: number; y: number }>;
export type AnnotationRect = Readonly<{
  origin: AnnotationPoint;
  size: Readonly<{ height: number; width: number }>;
}>;

export const DURABLE_ANNOTATION_TYPES = [
  1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 28,
] as const;
export type DurableAnnotationType = (typeof DURABLE_ANNOTATION_TYPES)[number];

export type PersistedAnnotation = Readonly<{
  id: string;
  page_index: number;
  type: DurableAnnotationType;
  rect: AnnotationRect;
  author?: string;
  background_color?: string;
  blend_mode?: number;
  callout_line?: AnnotationPoint[];
  cloudy_border_intensity?: number;
  color?: string;
  contents?: string;
  created?: string;
  default_style?: string;
  flags?: string[];
  font_color?: string;
  font_family?: number;
  font_size?: number;
  icon?: number;
  in_reply_to_id?: string;
  ink_list?: ReadonlyArray<Readonly<{ points: AnnotationPoint[] }>>;
  intent?: string;
  line_ending?: number;
  line_endings?: Readonly<{ end: number; start: number }>;
  line_points?: Readonly<{ end: AnnotationPoint; start: AnnotationPoint }>;
  modified?: string;
  name?: number;
  opacity?: number;
  overlay_color?: string;
  overlay_text?: string;
  overlay_text_repeat?: boolean;
  rectangle_differences?: Readonly<{
    bottom: number;
    left: number;
    right: number;
    top: number;
  }>;
  reply_type?: number;
  rich_content?: string;
  rotation?: number;
  segment_rects?: AnnotationRect[];
  state?:
    | "Marked"
    | "Unmarked"
    | "Accepted"
    | "Rejected"
    | "Completed"
    | "Cancelled"
    | "None";
  state_model?: "Marked" | "Review";
  stroke_color?: string;
  stroke_dash_array?: number[];
  stroke_style?: number;
  stroke_width?: number;
  subject?: string;
  text_align?: number;
  unrotated_rect?: AnnotationRect;
  vertical_align?: number;
  vertices?: AnnotationPoint[];
}>;

export type AnnotationSnapshot = Readonly<{
  annotations: PersistedAnnotation[];
  deleted_annotation_ids: string[];
  version: 1;
}>;

export type AnnotationSnapshotRead = Readonly<{
  revision: number;
  snapshot: AnnotationSnapshot;
}>;

export const ANNOTATION_SNAPSHOT_LIMITS = {
  maxAnnotations: 1_000,
  maxBytes: 2 * 1024 * 1024,
  maxGeometryPoints: 4_096,
  maxIdLength: 256,
  maxTextLength: 16_384,
} as const;

const durableTypes = new Set<number>(DURABLE_ANNOTATION_TYPES);
const STRING_KEYS = [
  "author",
  "backgroundColor",
  "color",
  "contents",
  "defaultStyle",
  "fontColor",
  "inReplyToId",
  "intent",
  "overlayColor",
  "overlayText",
  "richContent",
  "state",
  "stateModel",
  "strokeColor",
  "subject",
] as const;
const NUMBER_KEYS = [
  "blendMode",
  "cloudyBorderIntensity",
  "fontFamily",
  "fontSize",
  "icon",
  "lineEnding",
  "name",
  "opacity",
  "replyType",
  "rotation",
  "strokeStyle",
  "strokeWidth",
  "textAlign",
  "verticalAlign",
] as const;
const SNAKE_CASE: Readonly<Record<string, string>> = {
  backgroundColor: "background_color",
  blendMode: "blend_mode",
  calloutLine: "callout_line",
  cloudyBorderIntensity: "cloudy_border_intensity",
  defaultStyle: "default_style",
  fontColor: "font_color",
  fontFamily: "font_family",
  fontSize: "font_size",
  inReplyToId: "in_reply_to_id",
  inkList: "ink_list",
  lineEnding: "line_ending",
  lineEndings: "line_endings",
  linePoints: "line_points",
  overlayColor: "overlay_color",
  overlayText: "overlay_text",
  overlayTextRepeat: "overlay_text_repeat",
  rectangleDifferences: "rectangle_differences",
  replyType: "reply_type",
  richContent: "rich_content",
  segmentRects: "segment_rects",
  strokeColor: "stroke_color",
  strokeDashArray: "stroke_dash_array",
  strokeStyle: "stroke_style",
  strokeWidth: "stroke_width",
  stateModel: "state_model",
  textAlign: "text_align",
  unrotatedRect: "unrotated_rect",
  verticalAlign: "vertical_align",
};
const CAMEL_CASE = Object.fromEntries(
  Object.entries(SNAKE_CASE).map(([camel, snake]) => [snake, camel]),
) as Readonly<Record<string, string>>;

const PERSISTED_ANNOTATION_KEYS = new Set([
  "id",
  "page_index",
  "type",
  "rect",
  "author",
  "background_color",
  "blend_mode",
  "callout_line",
  "cloudy_border_intensity",
  "color",
  "contents",
  "created",
  "default_style",
  "flags",
  "font_color",
  "font_family",
  "font_size",
  "icon",
  "in_reply_to_id",
  "ink_list",
  "intent",
  "line_ending",
  "line_endings",
  "line_points",
  "modified",
  "name",
  "opacity",
  "overlay_color",
  "overlay_text",
  "overlay_text_repeat",
  "rectangle_differences",
  "reply_type",
  "rich_content",
  "rotation",
  "segment_rects",
  "state",
  "state_model",
  "stroke_color",
  "stroke_dash_array",
  "stroke_style",
  "stroke_width",
  "subject",
  "text_align",
  "unrotated_rect",
  "vertical_align",
  "vertices",
]);

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function requireExactKeys(
  value: unknown,
  allowed: ReadonlySet<string>,
  field: string,
): Record<string, unknown> {
  const item = record(value);
  if (!item || Object.keys(item).some((key) => !allowed.has(key))) {
    throw new Error(`Annotation ${field} contains unknown fields.`);
  }
  return item;
}

function finiteNumber(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`Annotation ${field} must be a finite number.`);
  }
  return value;
}

function point(value: unknown, field: string): AnnotationPoint {
  const item = record(value);
  if (!item) throw new Error(`Annotation ${field} must be a point.`);
  return {
    x: finiteNumber(item.x, `${field}.x`),
    y: finiteNumber(item.y, `${field}.y`),
  };
}

function rect(value: unknown, field: string): AnnotationRect {
  const item = record(value);
  const size = record(item?.size);
  if (!item || !size)
    throw new Error(`Annotation ${field} must be a rectangle.`);
  return {
    origin: point(item.origin, `${field}.origin`),
    size: {
      height: finiteNumber(size.height, `${field}.size.height`),
      width: finiteNumber(size.width, `${field}.size.width`),
    },
  };
}

function points(value: unknown, field: string): AnnotationPoint[] {
  if (!Array.isArray(value))
    throw new Error(`Annotation ${field} must be an array.`);
  return value.map((item, index) => point(item, `${field}[${index}]`));
}

function isoTimestamp(value: unknown, field: string): string {
  if (!(value instanceof Date) || Number.isNaN(value.getTime())) {
    throw new Error(`Annotation ${field} must be a valid Date.`);
  }
  return value.toISOString();
}

function dateFromIsoTimestamp(value: unknown, field: string): Date {
  if (typeof value !== "string") {
    throw new Error(`Annotation ${field} must be an ISO timestamp.`);
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime()) || parsed.toISOString() !== value) {
    throw new Error(`Annotation ${field} must be an ISO timestamp.`);
  }
  return parsed;
}

export function persistedAnnotationFromViewer(
  value: PdfAnnotationObject | Record<string, unknown>,
): PersistedAnnotation | null {
  const item = value as unknown as Record<string, unknown>;
  if (record(item.custom)?.transient === true) return null;
  const type = finiteNumber(item.type, "type");
  if (!durableTypes.has(type)) {
    const label = type === 13 ? "Stamp" : `Type ${type}`;
    throw new Error(
      `${label} annotations cannot be saved as structured state.`,
    );
  }
  if (typeof item.id !== "string" || item.id.length === 0) {
    throw new Error("Annotation id must be a non-empty string.");
  }
  const output: Record<string, unknown> = {
    id: item.id,
    page_index: finiteNumber(item.pageIndex, "pageIndex"),
    rect: rect(item.rect, "rect"),
    type,
  };
  if (item.unrotatedRect !== undefined) {
    output.unrotated_rect = rect(item.unrotatedRect, "unrotatedRect");
  }
  for (const key of ["created", "modified"] as const) {
    if (item[key] !== undefined) output[key] = isoTimestamp(item[key], key);
  }
  for (const key of STRING_KEYS) {
    if (item[key] === undefined) continue;
    if (typeof item[key] !== "string")
      throw new Error(`Annotation ${key} must be a string.`);
    output[SNAKE_CASE[key] ?? key] = item[key];
  }
  for (const key of NUMBER_KEYS) {
    if (item[key] === undefined) continue;
    output[SNAKE_CASE[key] ?? key] = finiteNumber(item[key], key);
  }
  const states = new Set([
    "Marked",
    "Unmarked",
    "Accepted",
    "Rejected",
    "Completed",
    "Cancelled",
    "None",
  ]);
  if (item.state !== undefined && !states.has(item.state as string)) {
    throw new Error("Annotation state is invalid.");
  }
  if (
    item.stateModel !== undefined &&
    item.stateModel !== "Marked" &&
    item.stateModel !== "Review"
  ) {
    throw new Error("Annotation stateModel is invalid.");
  }
  for (const key of ["name", "icon"] as const) {
    if (
      item[key] !== undefined &&
      (!Number.isInteger(item[key]) ||
        (item[key] as number) < -1 ||
        (item[key] as number) > 37)
    ) {
      throw new Error(`Annotation ${key} is invalid.`);
    }
  }
  if (item.overlayTextRepeat !== undefined) {
    if (typeof item.overlayTextRepeat !== "boolean")
      throw new Error("Annotation overlayTextRepeat must be boolean.");
    output.overlay_text_repeat = item.overlayTextRepeat;
  }
  if (item.flags !== undefined) {
    if (
      !Array.isArray(item.flags) ||
      item.flags.some((entry) => typeof entry !== "string")
    )
      throw new Error("Annotation flags must be strings.");
    output.flags = [...item.flags];
  }
  if (item.strokeDashArray !== undefined) {
    if (!Array.isArray(item.strokeDashArray))
      throw new Error("Annotation strokeDashArray must be an array.");
    output.stroke_dash_array = item.strokeDashArray.map((entry, index) =>
      finiteNumber(entry, `strokeDashArray[${index}]`),
    );
  }
  for (const key of ["vertices", "calloutLine"] as const) {
    if (item[key] !== undefined)
      output[SNAKE_CASE[key] ?? key] = points(item[key], key);
  }
  if (item.segmentRects !== undefined) {
    if (!Array.isArray(item.segmentRects))
      throw new Error("Annotation segmentRects must be an array.");
    output.segment_rects = item.segmentRects.map((entry, index) =>
      rect(entry, `segmentRects[${index}]`),
    );
  }
  if (item.inkList !== undefined) {
    if (!Array.isArray(item.inkList))
      throw new Error("Annotation inkList must be an array.");
    output.ink_list = item.inkList.map((entry, index) => {
      const stroke = record(entry);
      if (!stroke)
        throw new Error(`Annotation inkList[${index}] must be an object.`);
      return { points: points(stroke.points, `inkList[${index}].points`) };
    });
  }
  for (const key of [
    "linePoints",
    "lineEndings",
    "rectangleDifferences",
  ] as const) {
    if (item[key] === undefined) continue;
    const nested = record(item[key]);
    if (!nested) throw new Error(`Annotation ${key} must be an object.`);
    if (key === "linePoints") {
      output.line_points = {
        start: point(nested.start, "linePoints.start"),
        end: point(nested.end, "linePoints.end"),
      };
    } else if (key === "lineEndings") {
      output.line_endings = {
        start: finiteNumber(nested.start, "lineEndings.start"),
        end: finiteNumber(nested.end, "lineEndings.end"),
      };
    } else {
      output.rectangle_differences = Object.fromEntries(
        ["left", "top", "right", "bottom"].map((side) => [
          side,
          finiteNumber(nested[side], `rectangleDifferences.${side}`),
        ]),
      );
    }
  }
  return output as PersistedAnnotation;
}

export function viewerAnnotationFromPersisted(
  annotation: PersistedAnnotation,
): PdfAnnotationObject {
  const output: Record<string, unknown> = {
    id: annotation.id,
    pageIndex: annotation.page_index,
    rect: annotation.rect,
    type: annotation.type,
  };
  for (const key of ["created", "modified"] as const) {
    if (annotation[key] !== undefined) {
      output[key] = dateFromIsoTimestamp(annotation[key], key);
    }
  }
  for (const [key, value] of Object.entries(annotation)) {
    if (
      key === "id" ||
      key === "page_index" ||
      key === "rect" ||
      key === "type" ||
      key === "created" ||
      key === "modified" ||
      value === undefined
    )
      continue;
    output[CAMEL_CASE[key] ?? key] = value;
  }
  return output as unknown as PdfAnnotationObject;
}

export function assertBoundedAnnotationSnapshot(
  snapshot: AnnotationSnapshot,
): AnnotationSnapshot {
  const rawSnapshot = requireExactKeys(
    snapshot,
    new Set(["annotations", "deleted_annotation_ids", "version"]),
    "snapshot",
  );
  if (
    !Array.isArray(rawSnapshot.annotations) ||
    !Array.isArray(rawSnapshot.deleted_annotation_ids)
  ) {
    throw new Error("Annotation snapshot collections must be arrays.");
  }
  const {
    maxAnnotations,
    maxBytes,
    maxGeometryPoints,
    maxIdLength,
    maxTextLength,
  } = ANNOTATION_SNAPSHOT_LIMITS;
  if (snapshot.version !== 1)
    throw new Error("Unsupported annotation snapshot version.");
  if (
    snapshot.annotations.length + snapshot.deleted_annotation_ids.length >
    maxAnnotations
  ) {
    throw new Error("Annotation snapshot exceeds the annotation count limit.");
  }
  const ids = new Set<string>();
  for (const annotation of snapshot.annotations) {
    requireExactKeys(annotation, PERSISTED_ANNOTATION_KEYS, "object");
    if (
      !annotation.id ||
      annotation.id.length > maxIdLength ||
      ids.has(annotation.id)
    ) {
      throw new Error(
        "Annotation snapshot contains an invalid or duplicate id.",
      );
    }
    ids.add(annotation.id);
    if (
      !Number.isSafeInteger(annotation.page_index) ||
      annotation.page_index < 0 ||
      !durableTypes.has(annotation.type)
    ) {
      throw new Error("Annotation page or type is invalid.");
    }
    persistedAnnotationFromViewer(viewerAnnotationFromPersisted(annotation));
    if (annotation.rect.size.width < 0 || annotation.rect.size.height < 0) {
      throw new Error("Annotation rectangle dimensions must be nonnegative.");
    }
    requireExactKeys(annotation.rect, new Set(["origin", "size"]), "rect");
    requireExactKeys(
      annotation.rect.origin,
      new Set(["x", "y"]),
      "rect.origin",
    );
    requireExactKeys(
      annotation.rect.size,
      new Set(["height", "width"]),
      "rect.size",
    );
    if (annotation.unrotated_rect) {
      requireExactKeys(
        annotation.unrotated_rect,
        new Set(["origin", "size"]),
        "unrotated_rect",
      );
      requireExactKeys(
        annotation.unrotated_rect.origin,
        new Set(["x", "y"]),
        "unrotated_rect.origin",
      );
      requireExactKeys(
        annotation.unrotated_rect.size,
        new Set(["height", "width"]),
        "unrotated_rect.size",
      );
      if (
        annotation.unrotated_rect.size.width < 0 ||
        annotation.unrotated_rect.size.height < 0
      ) {
        throw new Error(
          "Annotation unrotated rectangle dimensions must be nonnegative.",
        );
      }
    }
    for (const [field, values, limit] of [
      ["vertices", annotation.vertices, maxGeometryPoints],
      ["callout_line", annotation.callout_line, 3],
      ["segment_rects", annotation.segment_rects, maxGeometryPoints],
      ["ink_list", annotation.ink_list, maxGeometryPoints],
      ["stroke_dash_array", annotation.stroke_dash_array, maxGeometryPoints],
      ["flags", annotation.flags, 10],
    ] as const) {
      if (
        values !== undefined &&
        (!Array.isArray(values) || values.length > limit)
      ) {
        throw new Error(`Annotation ${field} exceeds its array bound.`);
      }
    }
    for (const [field, values] of [
      ["vertices", annotation.vertices],
      ["callout_line", annotation.callout_line],
    ] as const) {
      values?.forEach((value) =>
        requireExactKeys(value, new Set(["x", "y"]), field),
      );
    }
    annotation.segment_rects?.forEach((value) => {
      requireExactKeys(value, new Set(["origin", "size"]), "segment_rects");
      requireExactKeys(
        value.origin,
        new Set(["x", "y"]),
        "segment_rects.origin",
      );
      requireExactKeys(
        value.size,
        new Set(["height", "width"]),
        "segment_rects.size",
      );
    });
    annotation.ink_list?.forEach((stroke) => {
      requireExactKeys(stroke, new Set(["points"]), "ink_list");
      if (
        !Array.isArray(stroke.points) ||
        stroke.points.length < 1 ||
        stroke.points.length > maxGeometryPoints
      ) {
        throw new Error("Annotation ink stroke points are invalid.");
      }
      stroke.points.forEach((value) =>
        requireExactKeys(value, new Set(["x", "y"]), "ink_list.points"),
      );
    });
    if (annotation.line_points) {
      requireExactKeys(
        annotation.line_points,
        new Set(["start", "end"]),
        "line_points",
      );
      requireExactKeys(
        annotation.line_points.start,
        new Set(["x", "y"]),
        "line_points.start",
      );
      requireExactKeys(
        annotation.line_points.end,
        new Set(["x", "y"]),
        "line_points.end",
      );
    }
    if (annotation.line_endings) {
      requireExactKeys(
        annotation.line_endings,
        new Set(["start", "end"]),
        "line_endings",
      );
    }
    if (annotation.rectangle_differences) {
      requireExactKeys(
        annotation.rectangle_differences,
        new Set(["left", "top", "right", "bottom"]),
        "rectangle_differences",
      );
    }
    const textValues = Object.entries(annotation)
      .filter(([, value]) => typeof value === "string")
      .map(([, value]) => value as string);
    if (textValues.some((value) => value.length > maxTextLength)) {
      throw new Error("Annotation text exceeds the supported length.");
    }
    for (const key of [
      "background_color",
      "color",
      "font_color",
      "overlay_color",
      "stroke_color",
    ] as const) {
      if (annotation[key] && annotation[key]!.length > 64) {
        throw new Error(
          "Annotation color metadata exceeds the supported length.",
        );
      }
    }
    const knownFlags = new Set([
      "invisible",
      "hidden",
      "print",
      "noZoom",
      "noRotate",
      "noView",
      "readOnly",
      "locked",
      "toggleNoView",
      "lockedContents",
    ]);
    if (
      (annotation.flags?.length ?? 0) > 10 ||
      annotation.flags?.some((flag) => !knownFlags.has(flag))
    ) {
      throw new Error("Annotation flags are invalid.");
    }
    const geometryPoints =
      (annotation.vertices?.length ?? 0) +
      (annotation.callout_line?.length ?? 0) +
      (annotation.segment_rects?.length ?? 0) * 4 +
      (annotation.ink_list?.reduce(
        (total, stroke) => total + stroke.points.length,
        0,
      ) ?? 0);
    if (geometryPoints > maxGeometryPoints) {
      throw new Error("Annotation geometry exceeds the supported point count.");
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
  if ([...deletedIds].some((id) => ids.has(id))) {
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
