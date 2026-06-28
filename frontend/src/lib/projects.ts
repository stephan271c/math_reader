import type { ProjectRead } from "@/lib/backend-api";

export function projectNameFromFileName(fileName: string): string {
  const trimmed = fileName.trim();
  if (!trimmed) {
    return "Untitled Project";
  }

  const withoutPath = trimmed.split(/[/\\]/).pop() ?? trimmed;
  const withoutExtension = withoutPath.replace(/\.[^/.\\]+$/, "").trim();
  return (withoutExtension || "Untitled Project").slice(0, 255);
}

export function normalizeActiveProjectId(
  projects: ProjectRead[],
  requestedProjectId: string | null | undefined,
): string {
  if (!requestedProjectId) {
    return projects[0]?.id ?? "";
  }
  return projects.some((project) => project.id === requestedProjectId)
    ? requestedProjectId
    : (projects[0]?.id ?? "");
}

export function resolveActiveProjectId({
  hasProjectIdQuery,
  persistedProjectId,
  projects,
  requestedProjectId,
}: {
  hasProjectIdQuery: boolean;
  persistedProjectId: string | null | undefined;
  projects: ProjectRead[];
  requestedProjectId: string;
}): string {
  const validProjectIds = new Set(projects.map((project) => project.id));

  if (requestedProjectId && validProjectIds.has(requestedProjectId)) {
    return requestedProjectId;
  }

  if (
    !hasProjectIdQuery &&
    persistedProjectId &&
    validProjectIds.has(persistedProjectId)
  ) {
    return persistedProjectId;
  }

  return projects[0]?.id ?? "";
}
