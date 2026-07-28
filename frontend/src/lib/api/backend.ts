import {
  createDocumentChatAnchor as createDocumentChatAnchorRequest,
  createProject as createProjectRequest,
  deleteDocumentChatAnchor as deleteDocumentChatAnchorRequest,
  deleteProject as deleteProjectRequest,
  getDocumentPdf,
  importArxivProjectDocument as importArxivProjectDocumentRequest,
  getDocumentStatementDetail as getDocumentStatementDetailRequest,
  listDocumentChatAnchors as listDocumentChatAnchorsRequest,
  listDocumentStatementCatalog as listDocumentStatementCatalogRequest,
  listProjectDocuments as listProjectDocumentsRequest,
  listProjects as listProjectsRequest,
  resolveDocumentSelection as resolveDocumentSelectionRequest,
  resumeDocumentStatements as resumeDocumentStatementsRequest,
  retryDocumentOcr as retryDocumentOcrRequest,
  retryDocumentRag as retryDocumentRagRequest,
  saveAnnotatedDocumentPdf as saveAnnotatedDocumentPdfRequest,
  updateProject as updateProjectRequest,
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
  SelectionResolveRequest,
} from "@/lib/api-client/types.gen";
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
  run: () => Promise<T>,
): Promise<T> {
  try {
    return await run();
  } catch (error) {
    throw toApiError(error, fallback);
  }
}

type ApiRequestOptions = Pick<RequestInit, "cache" | "signal">;

export async function listProjects(
  apiUrl: string,
  requestOptions: ApiRequestOptions = {},
): Promise<ProjectRead[]> {
  return withRequestError("Failed to load projects", () =>
    listProjectsRequest({
      baseUrl: apiUrl,
      throwOnError: true,
      ...requestOptions,
    }),
  );
}

export async function getProjectByName(
  apiUrl: string,
  name: string,
): Promise<ProjectRead | null> {
  const projects = await withRequestError("Failed to load project", () =>
    listProjectsRequest({
      baseUrl: apiUrl,
      query: { name },
      throwOnError: true,
    }),
  );
  return projects[0] ?? null;
}

export async function createProject(
  apiUrl: string,
  name: string,
): Promise<ProjectRead> {
  return withRequestError("Failed to create project", () =>
    createProjectRequest({
      baseUrl: apiUrl,
      body: { name },
      throwOnError: true,
    }),
  );
}

export async function updateProjectName(
  apiUrl: string,
  projectId: string,
  name: string,
): Promise<ProjectRead> {
  return withRequestError("Failed to update project", () =>
    updateProjectRequest({
      baseUrl: apiUrl,
      body: { name },
      path: { project_id: projectId },
      throwOnError: true,
    }),
  );
}

export async function deleteProject(
  apiUrl: string,
  projectId: string,
): Promise<void> {
  await withRequestError("Failed to delete project", () =>
    deleteProjectRequest({
      baseUrl: apiUrl,
      path: { project_id: projectId },
      throwOnError: true,
    }),
  );
}

export async function listProjectDocuments(
  apiUrl: string,
  projectId: string,
  requestOptions: ApiRequestOptions = {},
): Promise<DocumentRead[]> {
  return withRequestError("Failed to load project documents", () =>
    listProjectDocumentsRequest({
      baseUrl: apiUrl,
      path: { project_id: projectId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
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
      baseUrl: apiUrl,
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
      throwOnError: true,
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
      baseUrl: apiUrl,
      body: {
        arxiv_reference: arxivReference,
        ...(extractionPayload ? { extraction_config: extractionPayload } : {}),
      },
      path: { project_id: projectId },
      throwOnError: true,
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
      baseUrl: apiUrl,
      body: extractionPayload,
      path: { document_id: documentId },
      throwOnError: true,
    }),
  );
}

export async function requestDocumentRagIndexing(
  apiUrl: string,
  documentId: string,
): Promise<DocumentRead> {
  return withRequestError("Indexing request failed", () =>
    retryDocumentRagRequest({
      baseUrl: apiUrl,
      path: { document_id: documentId },
      throwOnError: true,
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
      baseUrl: apiUrl,
      body: extractionPayload,
      path: { document_id: documentId },
      query: options?.forceRefresh ? { force_refresh: true } : undefined,
      throwOnError: true,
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
      baseUrl: apiUrl,
      parseAs: "arrayBuffer",
      path: { document_id: documentId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
  // TODO: Remove this cast if Hey API exposes parseAs-specific binary response
  // typing. The generated schema type is Blob/File, but arrayBuffer parsing
  // returns ArrayBuffer at runtime.
  return data as unknown as ArrayBuffer;
}

export async function saveAnnotatedDocumentPdf(
  apiUrl: string,
  documentId: string,
  file: File,
  requestOptions: ApiRequestOptions = {},
): Promise<DocumentAnnotationMetadata> {
  return withRequestError("Annotated PDF save failed", () =>
    saveAnnotatedDocumentPdfRequest({
      baseUrl: apiUrl,
      body: { file },
      path: { document_id: documentId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
}

export async function listDocumentChatAnchors(
  apiUrl: string,
  documentId: string,
  requestOptions: ApiRequestOptions = {},
): Promise<DocumentChatAnchorRead[]> {
  return withRequestError("Failed to load chat anchors", () =>
    listDocumentChatAnchorsRequest({
      baseUrl: apiUrl,
      path: { document_id: documentId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
}

export async function listDocumentStatementCatalog(
  apiUrl: string,
  documentId: string,
  requestOptions: ApiRequestOptions = {},
): Promise<DocumentStatementCatalogItem[]> {
  return withRequestError("Failed to load statement catalog", () =>
    listDocumentStatementCatalogRequest({
      baseUrl: apiUrl,
      path: { document_id: documentId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
}

export async function getDocumentStatementDetail(
  apiUrl: string,
  documentId: string,
  statementIndex: number,
  requestOptions: ApiRequestOptions = {},
): Promise<DocumentStatementDetailRead> {
  return withRequestError("Failed to load statement detail", () =>
    getDocumentStatementDetailRequest({
      baseUrl: apiUrl,
      path: { document_id: documentId, statement_index: statementIndex },
      throwOnError: true,
      ...requestOptions,
    }),
  );
}

export async function createDocumentChatAnchor(
  apiUrl: string,
  documentId: string,
  payload: DocumentChatAnchorCreate,
): Promise<DocumentChatAnchorRead> {
  return withRequestError("Failed to create chat anchor", () =>
    createDocumentChatAnchorRequest({
      baseUrl: apiUrl,
      body: payload,
      path: { document_id: documentId },
      throwOnError: true,
    }),
  );
}

export async function deleteDocumentChatAnchor(
  apiUrl: string,
  documentId: string,
  anchorId: string,
): Promise<void> {
  await withRequestError("Failed to delete chat anchor", () =>
    deleteDocumentChatAnchorRequest({
      baseUrl: apiUrl,
      path: { document_id: documentId, anchor_id: anchorId },
      throwOnError: true,
    }),
  );
}

export async function resolveDocumentSelection(
  apiUrl: string,
  documentId: string,
  payload: SelectionResolveRequest,
  requestOptions: ApiRequestOptions = {},
): Promise<ResolvedSelection> {
  return withRequestError("Selection resolution failed", () =>
    resolveDocumentSelectionRequest({
      baseUrl: apiUrl,
      body: payload,
      path: { document_id: documentId },
      throwOnError: true,
      ...requestOptions,
    }),
  );
}
