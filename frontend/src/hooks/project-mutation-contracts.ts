import type {
  ProjectDeleteCapture,
  ProjectSelectionCapture,
} from "@/sections/workspace/workspace-navigation-coordinator";

export type ProjectCreateMutationVariables = {
  apiUrl: string;
  kind: "create" | "ensure";
  name: string;
  selectionCapture: ProjectSelectionCapture | null;
};

export type ProjectRenameMutationVariables = {
  apiUrl: string;
  name: string;
  projectId: string;
};

export type ProjectDeleteMutationVariables = {
  afterDeleteConfirmed?: () => void;
  apiUrl: string;
  deleteCapture: ProjectDeleteCapture | null;
  projectId: string;
};

export const projectMutationKeys = {
  create: ["project-actions", "create"] as const,
  delete: ["project-actions", "delete"] as const,
  rename: ["project-actions", "rename"] as const,
};

export function isProjectCreateMutationVariables(
  value: unknown,
): value is ProjectCreateMutationVariables {
  return (
    typeof value === "object" &&
    value !== null &&
    "apiUrl" in value &&
    typeof value.apiUrl === "string" &&
    "kind" in value &&
    (value.kind === "create" || value.kind === "ensure") &&
    "name" in value &&
    typeof value.name === "string" &&
    "selectionCapture" in value
  );
}

export function isProjectRenameMutationVariables(
  value: unknown,
): value is ProjectRenameMutationVariables {
  return (
    typeof value === "object" &&
    value !== null &&
    "apiUrl" in value &&
    typeof value.apiUrl === "string" &&
    "name" in value &&
    typeof value.name === "string" &&
    "projectId" in value &&
    typeof value.projectId === "string"
  );
}

export function isProjectDeleteMutationVariables(
  value: unknown,
): value is ProjectDeleteMutationVariables {
  return (
    typeof value === "object" &&
    value !== null &&
    "apiUrl" in value &&
    typeof value.apiUrl === "string" &&
    "projectId" in value &&
    typeof value.projectId === "string" &&
    "deleteCapture" in value
  );
}
