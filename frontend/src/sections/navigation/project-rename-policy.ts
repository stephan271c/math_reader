"use client";

export const PROJECT_NAME_MAX_LENGTH = 255;

export type ProjectRenameSubmission =
  | { kind: "cancel" }
  | { kind: "submit"; name: string };

export function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function projectRenameSubmission(
  draftName: string,
  currentName: string,
): ProjectRenameSubmission {
  const projectName = normalizeProjectNameDraft(draftName);
  if (!projectName || projectName === normalizeProjectNameDraft(currentName)) {
    return { kind: "cancel" };
  }
  return { kind: "submit", name: projectName };
}
