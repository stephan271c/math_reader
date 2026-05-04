export interface ProjectRead {
  id: string;
  name: string;
}

export interface DocumentRead {
  id: string;
  title: string;
  status: string;
}

export interface ExtractionPipelineSettings {
  apiKey: string;
  model: string;
  baseUrl: string;
  chunkLimit?: number;
}

const DEFAULT_EXTRACTION_CHUNK_LIMIT = 10_000;

function completeExtractionSettings(
  settings?: ExtractionPipelineSettings,
): ExtractionPipelineSettings | undefined {
  if (!settings) {
    return undefined;
  }
  const apiKey = settings.apiKey.trim();
  const model = settings.model.trim();
  const baseUrl = settings.baseUrl.trim();
  if (!apiKey || !model || !baseUrl) {
    return undefined;
  }
  return {
    apiKey,
    model,
    baseUrl,
    chunkLimit: settings.chunkLimit,
  };
}

async function responseErrorMessage(
  response: Response,
  fallback: string,
): Promise<string> {
  const contentType = response.headers.get("content-type") ?? "";
  let detail = "";

  try {
    if (contentType.includes("application/json")) {
      const body = (await response.json()) as unknown;
      const payload = body as { detail?: unknown };
      if (
        body &&
        typeof body === "object" &&
        "detail" in body &&
        (typeof payload.detail === "string" || Array.isArray(payload.detail))
      ) {
        detail =
          typeof payload.detail === "string"
            ? payload.detail
            : JSON.stringify(payload.detail);
      }
    } else {
      detail = await response.text();
    }
  } catch {
    detail = "";
  }

  return detail
    ? `${fallback}: ${response.status} - ${detail}`
    : `${fallback}: ${response.status}`;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "Request failed"));
  }
  return response.json() as Promise<T>;
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "Request failed"));
  }
  return response.json() as Promise<T>;
}

export async function fetchProjects(apiUrl: string): Promise<ProjectRead[]> {
  return fetchJson<ProjectRead[]>(`${apiUrl}/api/v1/projects`);
}

export async function fetchProjectByName(
  apiUrl: string,
  name: string,
): Promise<ProjectRead | null> {
  const projects = await fetchJson<ProjectRead[]>(
    `${apiUrl}/api/v1/projects?name=${encodeURIComponent(name)}`,
  );
  return projects.length > 0 ? projects[0] : null;
}

export async function createProject(
  apiUrl: string,
  name: string,
): Promise<ProjectRead> {
  return postJson<ProjectRead>(`${apiUrl}/api/v1/projects`, { name });
}

export async function fetchProjectDocuments(
  apiUrl: string,
  projectId: string,
): Promise<DocumentRead[]> {
  return fetchJson<DocumentRead[]>(
    `${apiUrl}/api/v1/projects/${projectId}/documents`,
  );
}

export async function uploadDocument(
  apiUrl: string,
  projectId: string,
  file: File,
  title?: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<DocumentRead> {
  const formData = new FormData();
  formData.append("file", file);
  if (title) {
    formData.append("title", title);
  }
  const extractionPayload = completeExtractionSettings(extractionSettings);
  if (extractionPayload) {
    formData.append("extraction_api_key", extractionPayload.apiKey);
    formData.append("extraction_model", extractionPayload.model);
    formData.append("extraction_base_url", extractionPayload.baseUrl);
    formData.append(
      "extraction_chunk_limit",
      String(extractionPayload.chunkLimit ?? DEFAULT_EXTRACTION_CHUNK_LIMIT),
    );
  }
  const response = await fetch(
    `${apiUrl}/api/v1/projects/${projectId}/documents/upload`,
    { method: "POST", body: formData },
  );
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "Upload failed"));
  }
  return response.json() as Promise<DocumentRead>;
}

export async function retryDocumentOcr(
  apiUrl: string,
  documentId: string,
  extractionSettings?: ExtractionPipelineSettings,
): Promise<DocumentRead> {
  const extractionPayload = completeExtractionSettings(extractionSettings);
  const response = await fetch(
    `${apiUrl}/api/v1/documents/${documentId}/ocr/retry`,
    {
      method: "POST",
      headers: extractionPayload
        ? {
            "Content-Type": "application/json",
          }
        : undefined,
      body: extractionPayload
        ? JSON.stringify({
            api_key: extractionPayload.apiKey,
            model: extractionPayload.model,
            base_url: extractionPayload.baseUrl,
            chunk_limit:
              extractionPayload.chunkLimit ?? DEFAULT_EXTRACTION_CHUNK_LIMIT,
          })
        : undefined,
    },
  );
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "OCR retry failed"));
  }
  return response.json() as Promise<DocumentRead>;
}

export async function fetchDocumentPdfBuffer(
  documentId: string,
  apiUrl: string,
): Promise<ArrayBuffer> {
  const target = new URL(
    `/api/documents/${documentId}/pdf`,
    window.location.origin,
  );
  target.searchParams.set("apiUrl", apiUrl);

  const response = await fetch(target.toString());
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "PDF request failed"));
  }
  return response.arrayBuffer();
}

export interface ResolvedSelection {
  document_id: string;
  text: string;
  raw_pdf_text: string;
  sentence_indices: number[];
  source_offsets: { start: number | null; end: number | null };
  matched_page_indices: number[];
  line_regions: Record<string, unknown>[];
  matched_blocks_by_page: Record<string, unknown>[];
  text_match_score: number;
  resolution_method: string;
}

export async function resolveDocumentSelection(
  apiUrl: string,
  documentId: string,
  payload: {
    pages: { page_index: number; rects: { x0: number; y0: number; x1: number; y1: number }[] }[];
    text: string;
  },
): Promise<ResolvedSelection> {
  return postJson<ResolvedSelection>(
    `${apiUrl}/api/v1/documents/${documentId}/selection/resolve`,
    payload,
  );
}
