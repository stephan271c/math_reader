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
  DocumentStatus,
  ExtractionPipelineConfig,
  UploadProjectDocumentData,
  ProjectRead,
  ResolvedSelectionResponse,
  ThreadSelectionHighlightPageRead,
  ThreadSelectionHighlightRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { toApiError } from "@/lib/api/errors";

export type { ProjectDocumentSummaryRead, DocumentStatus, ProjectRead };
export type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
  ChatAnchorOverlayTargetRead,
  ThreadSelectionHighlightPageRead,
  ThreadSelectionHighlightRead,
};
export type ExtractionPipelineSettings = {
  apiKey?: string;
  model?: string;
  provider?: string;
  baseUrl?: string;
  chunkLimit?: number;
  reasoningEffort?: string;
};
export type ResolvedSelection = ResolvedSelectionResponse;

function serializeExtractionOverrides(
  settings?: ExtractionPipelineSettings,
): ExtractionPipelineConfig | undefined {
  if (!settings) {
    return undefined;
  }
  const api_key = settings.apiKey?.trim();
  const model = settings.model?.trim();
  const provider = settings.provider?.trim();
  const base_url = settings.baseUrl?.trim();
  const reasoning_effort = settings.reasoningEffort?.trim();
  const payload: ExtractionPipelineConfig = {};
  if (api_key) payload.api_key = api_key;
  if (base_url) payload.base_url = base_url;
  if (model) payload.model = model;
  if (provider) payload.provider = provider;
  if (reasoning_effort) {
    payload.reasoning_effort = reasoning_effort;
  }
  if (
    settings.chunkLimit !== undefined &&
    Number.isFinite(settings.chunkLimit) &&
    settings.chunkLimit >= 1
  ) {
    payload.chunk_limit = settings.chunkLimit;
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
          ...(extractionPayload.api_key
            ? { extraction_api_key: extractionPayload.api_key }
            : {}),
          ...(extractionPayload.model
            ? { extraction_model: extractionPayload.model }
            : {}),
          ...(extractionPayload.provider
            ? { extraction_provider: extractionPayload.provider }
            : {}),
          ...(extractionPayload.base_url
            ? { extraction_base_url: extractionPayload.base_url }
            : {}),
          ...(extractionPayload.chunk_limit !== undefined
            ? { extraction_chunk_limit: extractionPayload.chunk_limit }
            : {}),
          ...(extractionPayload.reasoning_effort
            ? {
                extraction_reasoning_effort: extractionPayload.reasoning_effort,
              }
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
  arxivReference: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<ProjectDocumentSummaryRead> {
  const extractionPayload = serializeExtractionOverrides(extractionSettings);
  return withRequestError("arXiv import failed", () =>
    importArxivProjectDocumentRequest({
      client: backendClient(apiUrl),
      body: {
        arxiv_reference: arxivReference,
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
