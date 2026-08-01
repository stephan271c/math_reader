import { z } from "zod";

import type {
  PublicStatementMentionAnnotationsData,
  PublicStatementMentionResolution,
  PublicStatementSearchSourceIdentifier,
} from "@/lib/api-client/types.gen";
import type {
  RagSourcesData,
  StatementSearchSourceData,
  StatementNameIdentifierKind,
} from "@/lib/chat/types";
import type {
  DrawableHighlightRegion,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";

export const statementNameIdentifierKinds = {
  author_label: "author_label",
  system_number: "system_number",
  declared_alias: "declared_alias",
} as const satisfies Record<
  StatementNameIdentifierKind,
  StatementNameIdentifierKind
>;

export const statementNameIdentifierKindSchema = z.enum(
  statementNameIdentifierKinds,
);

export const statementMentionResolutionMethods = {
  exact: "exact",
  exact_alias: "exact_alias",
  exact_plural: "exact_plural",
  type_typo: "type_typo",
  unique_label_fallback: "unique_label_fallback",
  parent_label_fallback: "parent_label_fallback",
  duplicate_fallback: "duplicate_fallback",
  exact_untyped_name: "exact_untyped_name",
} as const satisfies Record<
  PublicStatementMentionResolution["method"],
  PublicStatementMentionResolution["method"]
>;

export const statementMentionMatchedLabelKinds = {
  author_label: "author_label",
  system_number: "system_number",
  declared_alias: "declared_alias",
  name: "name",
} as const satisfies Record<
  PublicStatementMentionResolution["matched_label_kind"],
  PublicStatementMentionResolution["matched_label_kind"]
>;

export const statementMentionLabelNormalizationTiers = {
  exact: "exact",
  terminal_punctuation: "terminal_punctuation",
  parent_subitem: "parent_subitem",
} as const satisfies Record<
  PublicStatementMentionResolution["label_normalization_tier"],
  PublicStatementMentionResolution["label_normalization_tier"]
>;

type StatementMentionTypeMatchMethod = NonNullable<
  PublicStatementMentionResolution["type_match_method"]
>;

export const statementMentionTypeMatchMethods = {
  exact: "exact",
  exact_alias: "exact_alias",
  exact_plural: "exact_plural",
  type_typo: "type_typo",
} as const satisfies Record<
  StatementMentionTypeMatchMethod,
  StatementMentionTypeMatchMethod
>;

export const statementMentionTieBreakers = {
  none: "none",
  statement_index: "statement_index",
} as const satisfies Record<
  PublicStatementMentionResolution["tie_breaker"],
  PublicStatementMentionResolution["tie_breaker"]
>;

const nonNegativeIntegerSchema = z
  .number()
  .int()
  .min(0)
  .refine((value) => Number.isFinite(value), "Expected a finite integer");

const positiveIntegerSchema = nonNegativeIntegerSchema.refine(
  (value) => value > 0,
  "Expected a positive integer",
);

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

export const statementSearchSourceTargetSchema = z
  .object({
    kind: z.enum(["statement", "proof"]),
    label: nonBlankStringSchema,
    page_indices: pageIndicesSchema,
    line_regions: lineRegionsSchema,
    pdf_regions: pdfRegionsSchema,
  })
  .strict();

export const statementSearchSourceIdentifierSchema = z
  .object({
    kind: statementNameIdentifierKindSchema,
    normalized_type: z.string().nullable().optional(),
    normalized_label: nonBlankStringSchema,
    display_value: nonBlankStringSchema,
  })
  .strict() satisfies z.ZodType<PublicStatementSearchSourceIdentifier>;

const statementMentionResolutionSchema = z
  .object({
    method: z.enum(statementMentionResolutionMethods),
    matched_label_kind: z.enum(statementMentionMatchedLabelKinds),
    label_normalization_tier: z.enum(statementMentionLabelNormalizationTiers),
    canonical_type: z.string().nullable(),
    matched_alias: z.string().nullable(),
    type_edit_distance: nonNegativeIntegerSchema.nullable(),
    type_match_method: z.enum(statementMentionTypeMatchMethods).nullable(),
    candidate_count: positiveIntegerSchema,
    tied_candidate_count: positiveIntegerSchema,
    ambiguous: z.boolean(),
    tie_breaker: z.enum(statementMentionTieBreakers),
    alternatives: z.array(nonNegativeIntegerSchema),
  })
  .strict()
  .superRefine((resolution, context) => {
    if (resolution.tied_candidate_count > resolution.candidate_count) {
      context.addIssue({
        code: "custom",
        message: "Tied candidates must be included in candidate count",
        path: ["tied_candidate_count"],
      });
    }
    const expectedAmbiguous = resolution.tied_candidate_count > 1;
    if (resolution.ambiguous !== expectedAmbiguous) {
      context.addIssue({
        code: "custom",
        message: "Ambiguity must match tied candidate count",
        path: ["ambiguous"],
      });
    }
    const expectedTieBreaker = expectedAmbiguous ? "statement_index" : "none";
    if (resolution.tie_breaker !== expectedTieBreaker) {
      context.addIssue({
        code: "custom",
        message: "Tie breaker must match ambiguity",
        path: ["tie_breaker"],
      });
    }
    const expectedAlternativeCount = expectedAmbiguous
      ? resolution.tied_candidate_count
      : 0;
    if (resolution.alternatives.length !== expectedAlternativeCount) {
      context.addIssue({
        code: "custom",
        message: "Alternatives must match tied candidates",
        path: ["alternatives"],
      });
    }
    if (
      new Set(resolution.alternatives).size !== resolution.alternatives.length
    ) {
      context.addIssue({
        code: "custom",
        message: "Alternatives must be unique",
        path: ["alternatives"],
      });
    }
  }) satisfies z.ZodType<PublicStatementMentionResolution>;

const statementMentionOccurrenceSchema = z
  .object({
    text_part_index: nonNegativeIntegerSchema,
    start_utf16: nonNegativeIntegerSchema,
    end_utf16: nonNegativeIntegerSchema,
    overlap_group: nonBlankUnmodifiedStringSchema.nullable(),
    statement_index: nonNegativeIntegerSchema,
    statement_name: nonBlankUnmodifiedStringSchema,
    resolution: statementMentionResolutionSchema,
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
    if (
      occurrence.resolution.ambiguous &&
      !occurrence.resolution.alternatives.includes(occurrence.statement_index)
    ) {
      context.addIssue({
        code: "custom",
        message: "Ambiguous alternatives must include the selected statement",
        path: ["resolution", "alternatives"],
      });
    }
  });

export const statementMentionAnnotationsDataSchema = z
  .object({
    occurrences: z.array(statementMentionOccurrenceSchema),
  })
  .strict() satisfies z.ZodType<PublicStatementMentionAnnotationsData>;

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
