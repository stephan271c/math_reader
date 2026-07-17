import { z } from "zod";

import type { ChatMessageRead } from "@/lib/api-client/types.gen";
import {
  ragSourcesDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";
import type {
  ChatMessageSelection,
  PdfChatMetadata,
  PdfChatMessage,
} from "@/lib/chat/types";

const finiteNumberSchema = z.number().refine((value) => Number.isFinite(value));
const selectionRectSchema = z
  .object({
    x0: finiteNumberSchema,
    y0: finiteNumberSchema,
    x1: finiteNumberSchema,
    y1: finiteNumberSchema,
  })
  .passthrough()
  .refine((rect) => {
    const width = rect.x1 - rect.x0;
    const height = rect.y1 - rect.y0;
    return (
      width > 0 &&
      height > 0 &&
      Number.isFinite(width) &&
      Number.isFinite(height)
    );
  });
const selectionPageSchema = z
  .object({
    page_index: z.number().int().min(0),
    rects: z.array(selectionRectSchema).min(1),
  })
  .passthrough();
const selectionMetadataSchema = z
  .object({
    document_id: z.string().min(1),
    document_title: z.string().optional().nullable(),
    pages: z.array(selectionPageSchema).min(1),
    text: z.string().refine((text) => text.trim().length > 0),
  })
  .passthrough();

const textStateSchema = z.enum(["streaming", "done"]).optional();
const persistedStepStartPartSchema = z
  .object({ type: z.literal("step-start") })
  .strict();
const persistedTextPartSchema = z
  .object({
    type: z.union([z.literal("text"), z.literal("reasoning")]),
    text: z.string(),
    state: textStateSchema,
  })
  .strict();

const nonNegativeIntegerSchema = z.number().int().min(0);
const positiveIntegerSchema = z.number().int().min(1);
const nullableLineNumberSchema = nonNegativeIntegerSchema.nullable();
const noInputSchema = z.object({}).strict();
const documentStatusSchema = z.enum([
  "no_ocr_markdown",
  "ocr_markdown_no_rag_chunks",
  "fully_indexed",
]);
const documentSummarySchema = z
  .object({
    id: z.string(),
    title: z.string(),
    status: documentStatusSchema,
  })
  .strict();
const statementMarkdownLocationSchema = z
  .object({
    start_line: nullableLineNumberSchema,
    end_line: nullableLineNumberSchema,
    start_offset: nullableLineNumberSchema,
    end_offset: nullableLineNumberSchema,
  })
  .strict();
const retrievalStatementMarkdownLocationSchema = z
  .object({
    start_line: nullableLineNumberSchema,
    end_line: nullableLineNumberSchema,
    start_offset: nullableLineNumberSchema.optional(),
    end_offset: nullableLineNumberSchema.optional(),
  })
  .strict();
const retrievalStatementResultSchema = z
  .object({
    name: z.string(),
    statement_type: z.string().nullable(),
    author_label: z.string().nullable(),
    system_number: z.string().nullable(),
    statement: z.string(),
    proof: z.string().nullable(),
    reference_names: z.array(z.string()),
    used_by_names: z.array(z.string()),
    markdown_location: retrievalStatementMarkdownLocationSchema,
    proof_markdown_location: retrievalStatementMarkdownLocationSchema,
  })
  .strict();
const retrievalResultSchema = z
  .object({
    document_id: z.string(),
    document_title: z.string(),
    document_ref: z.string(),
    chunk_id: z.string(),
    source_ref: z.string(),
    citation_id: z.string(),
    score: z.number(),
    text: z.string(),
    markdown_location: statementMarkdownLocationSchema,
    statements: z.array(retrievalStatementResultSchema),
  })
  .strict();
const documentMarkdownReadSchema = z
  .object({
    document_id: z.string(),
    title: z.string(),
    content_type: z.literal("ocr_markdown"),
    line_numbering: z.literal("1-indexed"),
    offset: positiveIntegerSchema,
    limit: positiveIntegerSchema,
    total_lines: positiveIntegerSchema,
    start_line: positiveIntegerSchema,
    end_line: positiveIntegerSchema,
    has_more: z.boolean(),
    next_offset: positiveIntegerSchema.nullable(),
    truncated_by: z.enum(["total_chars", "line_limit"]).nullable(),
    text: z.string(),
  })
  .strict();
const statementSearchResultSchema = z
  .object({
    document_id: z.string(),
    document_title: z.string(),
    name: z.string(),
    statement: z.string(),
    proof: z.string().nullable(),
    markdown_location: statementMarkdownLocationSchema,
    proof_markdown_location: statementMarkdownLocationSchema,
    equations: z.array(z.unknown()),
    references: z.array(z.string()),
    used_by: z.array(z.string()),
  })
  .strict();

function persistedToolPartSchema<
  Type extends `tool-${string}`,
  Input extends z.ZodTypeAny,
  Output extends z.ZodTypeAny,
>(type: Type, inputSchema: Input, outputSchema: Output) {
  // Backend persisted ui_parts store completed input and output states only;
  // live stream-only states such as input-streaming are intentionally dropped.
  const base = {
    type: z.literal(type),
    toolCallId: z.string().min(1),
    title: z.string(),
  };
  return z.union([
    z
      .object({
        ...base,
        state: z.literal("input-available"),
        input: inputSchema,
      })
      .strict(),
    z
      .object({
        ...base,
        state: z.literal("output-available"),
        input: inputSchema,
        output: outputSchema,
      })
      .strict(),
    z
      .object({
        ...base,
        state: z.literal("output-error"),
        input: inputSchema,
        errorText: z.string(),
      })
      .strict(),
  ]);
}

const persistedToolPartSchemaUnion = z.union([
  persistedToolPartSchema(
    "tool-list_project_documents",
    noInputSchema,
    z.array(documentSummarySchema),
  ),
  persistedToolPartSchema(
    "tool-retrieve_project_context",
    z
      .object({
        query: z.string(),
        scope: z
          .enum(["project", "current_pdf", "document"])
          .nullable()
          .optional(),
        document_id: z.string().nullable().optional(),
        limit: nonNegativeIntegerSchema.optional(),
      })
      .strict(),
    z.array(retrievalResultSchema),
  ),
  persistedToolPartSchema(
    "tool-read_file",
    z
      .object({
        document_id: z.string().nullable().optional(),
        offset: positiveIntegerSchema.optional(),
        limit: positiveIntegerSchema.optional(),
      })
      .strict(),
    documentMarkdownReadSchema,
  ),
  persistedToolPartSchema(
    "tool-statement_search",
    z
      .object({
        query: z.string(),
        document_id: z.string().nullable().optional(),
      })
      .strict(),
    statementSearchResultSchema.nullable(),
  ),
]);
const persistedStatementSearchSourcePartSchema = z
  .object({
    type: z.literal("data-statement-search-source"),
    id: z.string().min(1).optional(),
    data: statementSearchSourceDataSchema,
  })
  .strict();
const persistedRagSourcesPartSchema = z
  .object({
    type: z.literal("data-rag-sources"),
    id: z.string().min(1).optional(),
    data: ragSourcesDataSchema,
  })
  .strict();
const persistedUiPartSchema = z.union([
  persistedStepStartPartSchema,
  persistedTextPartSchema,
  persistedToolPartSchemaUnion,
  persistedStatementSearchSourcePartSchema,
  persistedRagSourcesPartSchema,
]);

function decodePersistedUiPart(
  part: unknown,
): PdfChatMessage["parts"][number] | null {
  const parsed = persistedUiPartSchema.safeParse(part);
  if (!parsed.success) return null;

  // Backend ChatMessageRead.metadata_json intentionally remains extensible
  // persisted JSON. The frontend owns the exact persisted ui_parts contract
  // here, so anything rendered from historical metadata must pass this strict
  // decoder boundary first.
  return parsed.data as PdfChatMessage["parts"][number];
}

export function decodeMessageSelections(
  message: ChatMessageRead,
): ChatMessageSelection[] | undefined {
  const selections = message.metadata_json?.selections;
  if (message.role !== "human") return undefined;
  if (!Array.isArray(selections)) return undefined;
  const parsed = z.array(selectionMetadataSchema).safeParse(selections);
  return parsed.success ? (parsed.data as ChatMessageSelection[]) : undefined;
}

export function decodePersistedUiParts(
  message: ChatMessageRead,
): PdfChatMessage["parts"] {
  const parts = message.metadata_json?.ui_parts;
  if (!Array.isArray(parts)) return [];

  const decodedParts: PdfChatMessage["parts"] = [];
  for (const part of parts) {
    const decodedPart = decodePersistedUiPart(part);
    if (decodedPart) decodedParts.push(decodedPart);
  }
  return decodedParts;
}

export function decodeCitationContext(
  message: ChatMessageRead,
): PdfChatMetadata["citation_context"] | undefined {
  const context = message.metadata_json?.citation_context;
  if (typeof context !== "object" || context === null) {
    return undefined;
  }
  const documentId = (context as { current_pdf_document_id?: unknown })
    .current_pdf_document_id;
  return typeof documentId === "string" && documentId.trim()
    ? { current_pdf_document_id: documentId.trim() }
    : undefined;
}
