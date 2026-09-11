import {
  getDocumentPdf,
  importArxivProjectDocument as importArxivProjectDocumentRequest,
  resumeDocumentStatements as resumeDocumentStatementsRequest,
  retryDocumentOcr as retryDocumentOcrRequest,
  uploadProjectDocument as uploadProjectDocumentRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
  ChatAnchorOverlayTargetRead,
  ProjectDocumentSummaryRead,
  ExtractionPipelineConfig,
  UploadProjectDocumentData,
  ProjectRead,
  ResolvedSelectionResponse,
  ThreadSelectionHighlightPageRead,
  ThreadSelectionHighlightRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { toApiError } from "@/lib/api/errors";

export type { ProjectDocumentSummaryRead, ProjectRead };
export type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
  ChatAnchorOverlayTargetRead,
  ThreadSelectionHighlightPageRead,
  ThreadSelectionHighlightRead,
};
export type ExtractionPipelineSettings = {
  chunkLimit?: number;
  concurrency?: number;
};
export type ResolvedSelection = ResolvedSelectionResponse;

function serializeExtractionOverrides(
  settings?: ExtractionPipelineSettings,
): ExtractionPipelineConfig | undefined {
  if (!settings) {
    return undefined;
  }
  const payload: ExtractionPipelineConfig = {};
  if (
    settings.chunkLimit !== undefined &&
    Number.isFinite(settings.chunkLimit) &&
    settings.chunkLimit >= 1
  ) {
    payload.chunk_limit = settings.chunkLimit;
  }
  if (
    settings.concurrency !== undefined &&
    Number.isSafeInteger(settings.concurrency) &&
    settings.concurrency >= 1
  ) {
    payload.concurrency = settings.concurrency;
  }
  return Object.keys(payload).length > 0 ? payload : undefined;
}

async function withRequestError<T>(
  fallback: string,
  run: () => Promise<T>,
): Promise<T> {
  try {
    return await run();
  } catch (error) {
    throw toApiError(error, fallback);
  }
}

export async function uploadProjectDocument(
  apiUrl: string,
  projectId: string,
  file: File,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<ProjectDocumentSummaryRead> {
  const extractionPayload = serializeExtractionOverrides(extractionSettings);
  const body: UploadProjectDocumentData["body"] = {
    file,
    ...(extractionPayload
      ? {
          ...(extractionPayload.chunk_limit !== undefined
            ? { extraction_chunk_limit: extractionPayload.chunk_limit }
            : {}),
          ...(extractionPayload.concurrency !== undefined
            ? { extraction_concurrency: extractionPayload.concurrency }
            : {}),
        }
      : {}),
  };
  return withRequestError("Upload failed", () =>
    uploadProjectDocumentRequest({
      client: backendClient(apiUrl),
      body,
      path: { project_id: projectId },
    }),
  );
}

export async function importArxivProjectDocument(
  apiUrl: string,
  projectId: string,
  arxivIdentifier: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<ProjectDocumentSummaryRead> {
  const extractionPayload = serializeExtractionOverrides(extractionSettings);
  return withRequestError("arXiv import failed", () =>
    importArxivProjectDocumentRequest({
      client: backendClient(apiUrl),
      body: {
        arxiv_identifier: arxivIdentifier,
        ...(extractionPayload ? { extraction_config: extractionPayload } : {}),
      },
      path: { project_id: projectId },
    }),
  );
}

export async function retryDocumentOcr(
  apiUrl: string,
  documentId: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<void> {
  const extractionPayload = serializeExtractionOverrides(extractionSettings);
  await withRequestError("OCR retry failed", () =>
    retryDocumentOcrRequest({
      client: backendClient(apiUrl),
      body: extractionPayload,
      path: { document_id: documentId },
    }),
  );
}

export async function resumeDocumentStatements(
  apiUrl: string,
  documentId: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<void> {
  const extractionPayload = serializeExtractionOverrides(extractionSettings);
  await withRequestError("Statement extraction resume failed", () =>
    resumeDocumentStatementsRequest({
      client: backendClient(apiUrl),
      body: extractionPayload,
      path: { document_id: documentId },
    }),
  );
}

export async function getDocumentPdfBuffer(
  documentId: string,
  apiUrl: string,
  requestOptions: Pick<RequestInit, "signal"> = {},
): Promise<ArrayBuffer> {
  const data = await withRequestError("PDF request failed", () =>
    getDocumentPdf({
      client: backendClient(apiUrl),
      parseAs: "arrayBuffer",
      path: { document_id: documentId },
      ...requestOptions,
    }),
  );
  // TODO: Remove this cast if Hey API exposes parseAs-specific binary response
  // typing. The generated schema type is Blob/File, but arrayBuffer parsing
  // returns ArrayBuffer at runtime.
  return data as unknown as ArrayBuffer;
}
