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

export interface SelectionPage {
  page_index: number;
  rects: SelectionRect[];
}

export interface PendingSelection {
  document_id: string;
  pages: SelectionPage[];
  text: string;
}

export function formatSelectionPages(pages: SelectionPage[]): string {
  if (!pages.length) {
    return "no pages";
  }

  const pageNumbers = [...new Set(pages.map((page) => page.page_index + 1))].sort(
    (left, right) => left - right,
  );

  if (pageNumbers.length === 1) {
    return `page ${pageNumbers[0]}`;
  }

  const isContiguous = pageNumbers.every((page, index) =>
    index === 0 ? true : page === pageNumbers[index - 1] + 1,
  );
  if (isContiguous) {
    return `pages ${pageNumbers[0]}-${pageNumbers[pageNumbers.length - 1]}`;
  }

  return `pages ${pageNumbers.join(", ")}`;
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
