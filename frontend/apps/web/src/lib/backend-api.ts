export interface ProjectRead {
  id: string;
  name: string;
  description?: string | null;
}

export interface DocumentRead {
  id: string;
  title: string;
  status: string;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function fetchProjects(apiUrl: string): Promise<ProjectRead[]> {
  return fetchJson<ProjectRead[]>(`${apiUrl}/api/v1/projects`);
}

export async function fetchProjectDocuments(
  apiUrl: string,
  projectId: string,
): Promise<DocumentRead[]> {
  return fetchJson<DocumentRead[]>(
    `${apiUrl}/api/v1/projects/${projectId}/documents`,
  );
}
