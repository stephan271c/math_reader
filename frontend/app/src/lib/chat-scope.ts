export interface ChatConfigurable {
  [key: string]: unknown;
  project_id: string;
  document_ids?: string[];
}

export interface SelectionRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PendingSelection {
  document_id: string;
  page_index: number;
  rects: SelectionRect[];
  text: string;
}

export function parseDocumentIds(value: string): string[] {
  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

export function serializeDocumentIds(value: string[]): string {
  return [...new Set(value)].join(",");
}

export function buildConfigurableScope(
  projectId: string,
  documentIds: string[],
): ChatConfigurable {
  return {
    project_id: projectId,
    ...(documentIds.length ? { document_ids: documentIds } : {}),
  };
}

export function buildThreadMetadata(
  existingMetadata: Record<string, unknown> | undefined,
  projectId: string,
  documentIds: string[],
): Record<string, unknown> {
  return {
    ...(existingMetadata ?? {}),
    project_id: projectId,
    document_ids: documentIds,
  };
}

export function buildSubmitPayload(
  messages: Message[],
  selection: PendingSelection | null,
): { messages: Message[]; selection?: PendingSelection } {
  return {
    messages,
    ...(selection ? { selection } : {}),
  };
}
import type { Message } from "@langchain/langgraph-sdk";
