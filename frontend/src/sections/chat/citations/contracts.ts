import { z } from "zod";

import type {
  CitationPreferredTarget,
  RagSourceData,
  RagSourcesData,
  StatementMentionAnnotationsData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import type {
  DrawableHighlightRegion,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";

const nonNegativeIntegerSchema = z
  .number()
  .int()
  .min(0)
  .refine((value) => Number.isFinite(value), "Expected a finite integer");

const finiteNumberSchema = z
  .number()
  .refine((value) => Number.isFinite(value), "Expected a finite number");

const nonBlankStringSchema = z
  .string()
  .transform((value) => value.trim())
  .refine((value) => value.length > 0, "Expected a non-empty string");

const nonBlankUnmodifiedStringSchema = z
  .string()
  .refine((value) => value.trim().length > 0, "Expected a non-empty string");

function codePointBoundedStringSchema(maxLength: number) {
  return z
    .string()
    .refine(
      (value) => Array.from(value).length <= maxLength,
      `Expected at most ${maxLength} Unicode code points`,
    );
}

const bbox2dSchema = z
  .tuple([
    finiteNumberSchema,
    finiteNumberSchema,
    finiteNumberSchema,
    finiteNumberSchema,
  ])
  .refine(
    ([x0, y0, x1, y1]) => x0 < x1 && y0 < y1,
    "Expected bbox_2d to satisfy x0 < x1 and y0 < y1",
  );

export const pdfRegionSchema = z
  .object({
    page_index: nonNegativeIntegerSchema,
    bbox_2d: bbox2dSchema,
  })
  .strict() satisfies z.ZodType<DrawableHighlightRegion>;

export const lineRegionSchema = z
  .object({
    page_index: nonNegativeIntegerSchema,
    bbox_2d: bbox2dSchema.nullable(),
    global_line_index: nonNegativeIntegerSchema.optional(),
    block_index: nonNegativeIntegerSchema.optional(),
    line_index: nonNegativeIntegerSchema.optional(),
  })
  .strict()
  .superRefine((region, context) => {
    const hasBlockIndex = region.block_index !== undefined;
    const hasLineIndex = region.line_index !== undefined;
    if (hasBlockIndex !== hasLineIndex) {
      context.addIssue({
        code: "custom",
        message: "block_index and line_index must be provided together",
        path: hasBlockIndex ? ["line_index"] : ["block_index"],
      });
    }
    if (
      region.bbox_2d === null &&
      region.global_line_index === undefined &&
      !hasBlockIndex
    ) {
      context.addIssue({
        code: "custom",
        message:
          "line region must include bbox_2d, global_line_index, or block_index/line_index",
      });
    }
  }) satisfies z.ZodType<SourceHighlightRegion>;

export const pageIndicesSchema = z.array(nonNegativeIntegerSchema);
export const lineRegionsSchema = z.array(lineRegionSchema);
export const pdfRegionsSchema = z.array(pdfRegionSchema);

export const citationPreferredTargetSchema = z.discriminatedUnion("kind", [
  z
    .object({
      kind: z.literal("lines"),
      regions: lineRegionsSchema.min(1),
    })
    .strict(),
  z
    .object({
      kind: z.literal("pdf"),
      pageIndices: pageIndicesSchema,
      regions: pdfRegionsSchema,
    })
    .strict()
    .refine(
      (target) => target.pageIndices.length > 0 || target.regions.length > 0,
      "Expected PDF target geometry",
    ),
]) satisfies z.ZodType<CitationPreferredTarget>;

const statementMentionOccurrenceSchema = z
  .object({
    text_part_index: nonNegativeIntegerSchema,
    start_utf16: nonNegativeIntegerSchema,
    end_utf16: nonNegativeIntegerSchema,
    overlap_group: nonBlankUnmodifiedStringSchema.nullable(),
    statement_index: nonNegativeIntegerSchema,
    statement_name: nonBlankUnmodifiedStringSchema,
  })
  .strict()
  .superRefine((occurrence, context) => {
    if (occurrence.end_utf16 <= occurrence.start_utf16) {
      context.addIssue({
        code: "custom",
        message: "Statement mention span must be non-empty",
        path: ["end_utf16"],
      });
    }
  });

export const statementMentionAnnotationsDataSchema = z
  .object({
    occurrences: z.array(statementMentionOccurrenceSchema),
  })
  .strict() satisfies z.ZodType<StatementMentionAnnotationsData>;

export const statementSearchSourceDataSchema = z
  .object({
    citationId: nonBlankStringSchema,
    documentId: nonBlankStringSchema,
    title: codePointBoundedStringSchema(160),
    statementIndex: nonNegativeIntegerSchema,
    name: codePointBoundedStringSchema(160),
    target: citationPreferredTargetSchema.nullable(),
    snippet: codePointBoundedStringSchema(800).nullable().optional(),
    name_resolution: z
      .object({
        method: z.string(),
        type_match_method: z.string().nullable(),
        ambiguous: z.boolean(),
        candidate_count: nonNegativeIntegerSchema,
      })
      .strict()
      .optional(),
  })
  .strict() satisfies z.ZodType<StatementSearchSourceData>;

export const ragSourceDataSchema = z
  .object({
    citationId: nonBlankStringSchema,
    sourceRef: nonBlankStringSchema,
    documentId: nonBlankStringSchema,
    title: codePointBoundedStringSchema(160),
    chunkId: nonBlankStringSchema,
    target: citationPreferredTargetSchema.nullable(),
    snippet: codePointBoundedStringSchema(320).nullable(),
    companions: z
      .array(
        z
          .object({
            statementIndex: nonNegativeIntegerSchema,
            name: codePointBoundedStringSchema(160),
            partKind: z.enum(["statement", "proof"]),
            target: citationPreferredTargetSchema.nullable(),
          })
          .strict(),
      )
      .optional(),
  })
  .strict() satisfies z.ZodType<RagSourceData>;

export const ragSourcesDataSchema = z
  .object({
    sources: z.array(ragSourceDataSchema),
  })
  .strict() satisfies z.ZodType<RagSourcesData>;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function decodeStatementSearchSourceData(
  value: unknown,
): StatementSearchSourceData | null {
  const parsed = statementSearchSourceDataSchema.safeParse(value);
  return parsed.success ? parsed.data : null;
}

export function decodeStatementSearchSourceDataPart(
  part: unknown,
): StatementSearchSourceData | null {
  if (
    !isObject(part) ||
    part.type !== "data-statement-search-source" ||
    !("data" in part)
  ) {
    return null;
  }
  return decodeStatementSearchSourceData(part.data);
}

export function decodeRagSourcesData(value: unknown): RagSourcesData | null {
  const parsed = ragSourcesDataSchema.safeParse(value);
  return parsed.success ? parsed.data : null;
}

export function decodePageIndices(value: unknown): number[] | null {
  const parsed = pageIndicesSchema.safeParse(value);
  return parsed.success ? parsed.data : null;
}

export function decodeLineRegions(
  value: unknown,
): SourceHighlightRegion[] | null {
  const parsed = lineRegionsSchema.safeParse(value);
  return parsed.success ? parsed.data : null;
}

export function decodePdfRegions(
  value: unknown,
): DrawableHighlightRegion[] | null {
  const parsed = pdfRegionsSchema.safeParse(value);
  return parsed.success ? parsed.data : null;
}
