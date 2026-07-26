import { z } from "zod";

import type {
  RagSourcesData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import type {
  DrawableHighlightRegion,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";
import { statementNameIdentifierKinds } from "@/sections/chat/citations/statement-name-identifier.generated";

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

const nullableStringSchema = z.string().nullable();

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
        code: z.ZodIssueCode.custom,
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
        code: z.ZodIssueCode.custom,
        message:
          "line region must include bbox_2d, global_line_index, or block_index/line_index",
      });
    }
  }) satisfies z.ZodType<SourceHighlightRegion>;

export const pageIndicesSchema = z.array(nonNegativeIntegerSchema);
export const lineRegionsSchema = z.array(lineRegionSchema);
export const pdfRegionsSchema = z.array(pdfRegionSchema);

export const statementSearchSourceTargetSchema = z
  .object({
    kind: z.enum(["statement", "proof"]),
    label: nonBlankStringSchema,
    page_indices: pageIndicesSchema,
    line_regions: lineRegionsSchema,
    pdf_regions: pdfRegionsSchema,
  })
  .strict();

const statementSearchSourceIdentifierSchema = z
  .object({
    kind: z.enum(statementNameIdentifierKinds),
    normalized_type: z.string().nullable(),
    normalized_label: nonBlankStringSchema,
    display_value: nonBlankStringSchema,
  })
  .strict();

export const statementSearchSourceDataSchema = z
  .object({
    toolCallId: nonBlankStringSchema,
    document_id: nonBlankStringSchema,
    document_title: z.string(),
    statement_index: nonNegativeIntegerSchema,
    name: z.string(),
    statement_type: z.string().nullable().optional(),
    author_label: z.string().nullable().optional(),
    system_number: z.string().nullable().optional(),
    identifiers: z.array(statementSearchSourceIdentifierSchema).optional(),
    aliases: z.array(nonBlankStringSchema).optional(),
    targets: z.array(statementSearchSourceTargetSchema),
  })
  .strict() satisfies z.ZodType<StatementSearchSourceData>;

export const ragSourceDataSchema = z
  .object({
    sourceId: nonBlankStringSchema,
    sourceRef: nonBlankStringSchema,
    documentId: nonBlankStringSchema,
    documentRef: nonBlankStringSchema,
    documentTitle: z.string(),
    chunkId: nonBlankStringSchema,
    citationId: nonBlankStringSchema,
    title: z.string(),
    pageIndices: pageIndicesSchema,
    markdownStartLine: nonNegativeIntegerSchema.nullable().default(null),
    markdownEndLine: nonNegativeIntegerSchema.nullable().default(null),
    line_regions: lineRegionsSchema,
    pdf_regions: pdfRegionsSchema,
    snippet: nullableStringSchema.default(null),
  })
  .strict();

export const ragSourcesDataSchema = z
  .object({
    toolCallId: nonBlankStringSchema,
    sources: z.array(ragSourceDataSchema),
  })
  .strict() satisfies z.ZodType<RagSourcesData, z.ZodTypeDef, unknown>;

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
