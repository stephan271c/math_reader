export interface ProjectRead {
  id: string;
  name: string;
}

export interface DocumentRead {
  id: string;
  title: string;
  status: string;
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
): Promise<DocumentRead> {
  const formData = new FormData();
  formData.append("file", file);
  if (title) {
    formData.append("title", title);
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
): Promise<DocumentRead> {
  const response = await fetch(
    `${apiUrl}/api/v1/documents/${documentId}/ocr/retry`,
    { method: "POST" },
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
