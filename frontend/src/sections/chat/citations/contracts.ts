import { z } from "zod";

import {
  zCitationRegionRead,
  zDocumentStatementCitationTargetRead,
  zPublicExternalSourceToolDisplayData,
  zPublicProjectDocumentDisplay,
  zPublicProjectDocumentsDisplayData,
  zPublicRagCitationSource,
  zPublicRagCompanionTarget,
  zPublicRagSourcesData,
  zPublicReadFileDisplayData,
  zPublicStatementMentionAnnotationsData,
  zPublicStatementSearchSourceData,
  zStrictSelectionRect,
} from "@/lib/api-client/zod.gen";
import { codePointBoundedString } from "@/lib/api/openapi-zod";

// These narrow overrides preserve the generated object authority while adding
// constraints that OpenAPI's generated Zod schema cannot currently express.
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
  snippet: codePointBoundedString(320).nullable(),
  title: codePointBoundedString(160),
});
const publicProjectDocumentDisplaySchema =
  zPublicProjectDocumentDisplay.safeExtend({
    title: codePointBoundedString(160),
  });

/**
 * Schema-derived UI data authorities. Transport payloads cross these generated
 * validators once, before they enter chat state or the query cache.
 */
export const statementMentionAnnotationsDataSchema =
  zPublicStatementMentionAnnotationsData;
export const statementSearchSourceDataSchema =
  zPublicStatementSearchSourceData.safeExtend({
    name: codePointBoundedString(160),
    regions: z.array(citationRegionIngressSchema),
    snippet: codePointBoundedString(800).nullish(),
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
  zPublicExternalSourceToolDisplayData;
export const projectDocumentsDisplayDataSchema =
  zPublicProjectDocumentsDisplayData.safeExtend({
    documents: z.array(publicProjectDocumentDisplaySchema).max(5),
  });
export const readFileDisplayDataSchema = zPublicReadFileDisplayData.safeExtend({
  document_title: codePointBoundedString(160),
  preview: codePointBoundedString(800),
});

/** AI SDK stream-boundary validators, keyed by UI data-part name. */
export const pdfChatDataPartSchemas = {
  "external-source-tool-result": externalSourceToolDisplayDataSchema,
  "project-documents-result": projectDocumentsDisplayDataSchema,
  "rag-sources": ragSourcesDataSchema,
  "read-file-result": readFileDisplayDataSchema,
  "statement-mention-annotations": statementMentionAnnotationsDataSchema,
  "statement-search-source": statementSearchSourceDataSchema,
};
