import {
  getDocumentPdf,
  importArxivProjectDocument as importArxivProjectDocumentRequest,
  resumeDocumentStatements as resumeDocumentStatementsRequest,
  retryDocumentOcr as retryDocumentOcrRequest,
  uploadProjectDocument as uploadProjectDocumentRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  DocumentAnnotationMetadata,
  DocumentChatAnchorCreate,
  DocumentChatAnchorRead,
  DocumentRead,
  DocumentStatus,
  DocumentStatementCatalogItem,
  DocumentStatementDetailRead,
  ExtractionPipelineConfig,
  ProjectRead,
  ResolvedSelectionResponse,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { toApiError } from "@/lib/api/errors";

export type { DocumentRead, DocumentStatus, ProjectRead };
export type {
  DocumentAnnotationMetadata,
  DocumentChatAnchorCreate,
  DocumentChatAnchorRead,
  DocumentStatementCatalogItem,
  DocumentStatementDetailRead,
};
export type ExtractionPipelineSettings = {
  apiKey: string;
  model: string;
  provider: string;
  baseUrl: string;
  chunkLimit?: number;
  reasoningEffort?: string;
};
export type ResolvedSelection = ResolvedSelectionResponse;

function completeExtractionSettings(
  settings?: ExtractionPipelineSettings,
): ExtractionPipelineConfig | undefined {
  if (!settings) {
    return undefined;
  }
  const api_key = settings.apiKey.trim();
  const model = settings.model.trim();
  const provider = settings.provider.trim() || "openai";
  const base_url = settings.baseUrl.trim();
  const reasoning_effort = settings.reasoningEffort?.trim();
  const payload: ExtractionPipelineConfig = {};
  if (api_key && model && base_url) {
    payload.api_key = api_key;
    payload.model = model;
    payload.provider = provider;
    payload.base_url = base_url;
  }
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
  run: () => Promise<{ data: T }>,
): Promise<T> {
  try {
    return (await run()).data;
  } catch (error) {
    throw toApiError(error, fallback);
  }
}

export async function uploadProjectDocument(
  apiUrl: string,
  projectId: string,
  file: File,
  title: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<DocumentRead> {
  const extractionPayload = completeExtractionSettings(extractionSettings);
  return withRequestError("Upload failed", () =>
    uploadProjectDocumentRequest({
      client: backendClient(apiUrl),
      body: {
        file,
        title,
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
                    extraction_reasoning_effort:
                      extractionPayload.reasoning_effort,
                  }
                : {}),
            }
          : {}),
      },
      path: { project_id: projectId },
    }),
  );
}

export async function importArxivProjectDocument(
  apiUrl: string,
  projectId: string,
  arxivReference: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<DocumentRead> {
  const extractionPayload = completeExtractionSettings(extractionSettings);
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
): Promise<DocumentRead> {
  const extractionPayload = completeExtractionSettings(extractionSettings);
  return withRequestError("OCR retry failed", () =>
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
  options?: { forceRefresh?: boolean },
): Promise<DocumentRead> {
  const extractionPayload = completeExtractionSettings(extractionSettings);
  return withRequestError("Statement extraction resume failed", () =>
    resumeDocumentStatementsRequest({
      client: backendClient(apiUrl),
      body: extractionPayload,
      path: { document_id: documentId },
      query: options?.forceRefresh ? { force_refresh: true } : undefined,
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
