import { z } from "zod";
import {
  CITABLE_EXTERNAL_SOURCE_HOSTS,
  isCitableExternalSource,
} from "./external-sources";

import {
  zCitationRegionRead,
  zPublicCitationExclusionsData,
  zDocumentStatementCitationTargetRead,
  zPublicExternalSourceArtifactEntry,
  zPublicExternalSourceToolDisplayData,
  zPublicProjectDocumentDisplay,
  zPublicProjectDocumentsDisplayData,
  zPublicRagCitationSource,
  zPublicRagCompanionTarget,
  zPublicRagSourcesData,
  zPublicReadFileCitationSource,
  zPublicReadFileDisplayData,
  zPublicSavedArtifactDisplayData,
  zPublicStatementSearchSourceData,
  zStrictSelectionRect,
} from "@/lib/api-client/zod.gen";
import { codePointBoundedString } from "@/lib/api/openapi-zod";

// These narrow overrides preserve the generated object authority while adding
// constraints that OpenAPI's generated Zod schema cannot currently express.
export const EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS = 50_000;

export const strictSelectionRectIngressSchema = zStrictSelectionRect.refine(
  ({ x0, x1, y0, y1 }) =>
    [x0, x1, y0, y1].every(Number.isFinite) && x0 < x1 && y0 < y1,
  "Citation rectangles must use finite coordinates with positive area",
);
export const citationRegionIngressSchema = zCitationRegionRead.safeExtend({
  rect: strictSelectionRectIngressSchema,
});

const publicRagCompanionTargetSchema = zPublicRagCompanionTarget.safeExtend({
  name: codePointBoundedString(160),
  regions: z.array(citationRegionIngressSchema),
});
const publicRagCitationSourceSchema = zPublicRagCitationSource.safeExtend({
  companions: z.array(publicRagCompanionTargetSchema),
  regions: z.array(citationRegionIngressSchema),
  snippet: z.string().nullable(),
  title: codePointBoundedString(160),
});
const publicReadFileCitationSourceSchema =
  zPublicReadFileCitationSource.safeExtend({
    regions: z.array(citationRegionIngressSchema).min(1).max(64),
    title: codePointBoundedString(160),
  });
const publicProjectDocumentDisplaySchema =
  zPublicProjectDocumentDisplay.safeExtend({
    title: codePointBoundedString(160),
  });
const publicExternalSourceArtifactEntrySchema =
  zPublicExternalSourceArtifactEntry.safeExtend({
    content: codePointBoundedString(
      EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ),
    previewMarkdown: codePointBoundedString(
      EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ).refine(
      (value) => value.trim().length > 0,
      "External-source preview Markdown must not be blank",
    ),
  });

/**
 * Schema-derived UI data authorities. Transport payloads cross these generated
 * validators once, before they enter chat state or the query cache.
 */
export const statementMentionAnnotationsDataSchema = z.strictObject({
  occurrences: z.array(
    z.strictObject({
      text_part_index: z.number().int().nonnegative(),
      start_utf16: z.number().int().nonnegative(),
      end_utf16: z.number().int().positive(),
      overlap_group: z.string().nullable(),
      statement_index: z.number().int().nonnegative(),
      statement_name: z.string().min(1),
      snippet: z.string().min(1).nullable(),
    }),
  ),
});
export const statementSearchSourceDataSchema =
  zPublicStatementSearchSourceData.safeExtend({
    name: codePointBoundedString(160),
    regions: z.array(citationRegionIngressSchema),
    snippet: z.string().nullish(),
    title: codePointBoundedString(160),
  });
export const ragSourcesDataSchema = zPublicRagSourcesData.safeExtend({
  sources: z.array(publicRagCitationSourceSchema),
});
export const documentStatementCitationTargetIngressSchema =
  zDocumentStatementCitationTargetRead.safeExtend({
    regions: z.array(citationRegionIngressSchema).max(64),
  });

export const externalSourceToolDisplayDataSchema =
  zPublicExternalSourceToolDisplayData
    .safeExtend({
      entries: z.array(publicExternalSourceArtifactEntrySchema).max(20),
    })
    .superRefine(({ entries }, context) => {
      const sourceRefIndexes = new Map<string, number>();
      entries.forEach((entry, index) => {
        const isLocal = isCitableExternalSource(entry.source);
        if (!isLocal && entry.sourceRef !== undefined) {
          context.addIssue({
            code: "custom",
            message: "External-source citation identity is unsupported",
            path: ["entries", index],
          });
          return;
        }
        if (entry.sourceRef !== undefined) {
          const previousIndex = sourceRefIndexes.get(entry.sourceRef!);
          if (previousIndex !== undefined) {
            context.addIssue({
              code: "custom",
              message: "External-source citation refs must be unique",
              path: ["entries", index, "sourceRef"],
            });
          } else {
            sourceRefIndexes.set(entry.sourceRef!, index);
          }
        }
        if (isCitableExternalSource(entry.source)) {
          const expectedHost = CITABLE_EXTERNAL_SOURCE_HOSTS[entry.source];
          try {
            const url = new URL(entry.canonical_url);
            if (
              url.protocol !== "https:" ||
              url.hostname !== expectedHost ||
              (url.port !== "" && url.port !== "443") ||
              url.username !== "" ||
              url.password !== ""
            ) {
              throw new Error("untrusted");
            }
          } catch {
            context.addIssue({
              code: "custom",
              message: "External-source canonical URL is not trusted",
              path: ["entries", index, "canonical_url"],
            });
          }
        }
      });
    });
export const projectDocumentsDisplayDataSchema =
  zPublicProjectDocumentsDisplayData.safeExtend({
    documents: z.array(publicProjectDocumentDisplaySchema).max(5),
  });
export const savedArtifactDisplayDataSchema =
  zPublicSavedArtifactDisplayData.safeExtend({
    filename: codePointBoundedString(255).min(1),
    title: codePointBoundedString(255).min(1),
  });
export const readFileDisplayDataSchema = zPublicReadFileDisplayData
  .safeExtend({
    document_title: codePointBoundedString(160),
    preview: codePointBoundedString(800),
    source: publicReadFileCitationSourceSchema.nullish(),
  })
  .superRefine((value, context) => {
    if (
      value.source &&
      (value.source.startLine !== value.start_line ||
        value.source.endLine !== value.end_line)
    ) {
      context.addIssue({
        code: "custom",
        message: "Read citation range must match the displayed range",
        path: ["source"],
      });
    }
  });

/** AI SDK stream-boundary validators, keyed by UI data-part name. */
export const pdfChatDataPartSchemas = {
  "citation-exclusions": zPublicCitationExclusionsData,
  "external-source-tool-result": externalSourceToolDisplayDataSchema,
  "project-documents-result": projectDocumentsDisplayDataSchema,
  "rag-sources": ragSourcesDataSchema,
  "read-file-result": readFileDisplayDataSchema,
  "saved-artifact-result": savedArtifactDisplayDataSchema,
  "statement-mention-annotations": statementMentionAnnotationsDataSchema,
  "statement-search-source": statementSearchSourceDataSchema,
};
