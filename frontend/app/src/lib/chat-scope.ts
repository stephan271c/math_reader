import type { Message } from "@langchain/langgraph-sdk";

export type AgentReasoningEffort =
  | ""
  | "default"
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh";
export type AgentVerbosity = "" | "low" | "medium" | "high";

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

export interface ChatRunContext {
  [key: string]: unknown;
  project_id: string;
  document_ids: string[];
  selection: PendingSelection | null;
  agentModel: string | null;
  agentApiKey: string | null;
  agentBaseUrl: string | null;
  agentReasoningEffort: Exclude<AgentReasoningEffort, ""> | null;
  agentVerbosity: Exclude<AgentVerbosity, ""> | null;
}

export interface AgentSettingsInput {
  agentModel?: string | null;
  agentApiKey?: string | null;
  agentBaseUrl?: string | null;
  agentReasoningEffort?: AgentReasoningEffort;
  agentVerbosity?: AgentVerbosity;
}

export function formatSelectionPages(pages: SelectionPage[]): string {
  if (!pages.length) {
    return "no pages";
  }

  const pageNumbers = [
    ...new Set(pages.map((page) => page.page_index + 1)),
  ].sort((left, right) => left - right);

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

function blankToNull(value: string | null | undefined): string | null {
  const trimmed = value?.trim();
  return trimmed ? trimmed : null;
}

function emptyToNull<T extends string>(value: T | "" | undefined): T | null {
  return value ? value : null;
}

export function buildRunContext(
  projectId: string,
  documentIds: string[],
  selection: PendingSelection | null,
  settings: AgentSettingsInput = {},
): ChatRunContext {
  return {
    project_id: projectId,
    document_ids: documentIds,
    selection,
    agentModel: blankToNull(settings.agentModel),
    agentApiKey: blankToNull(settings.agentApiKey),
    agentBaseUrl: blankToNull(settings.agentBaseUrl),
    agentReasoningEffort: emptyToNull(settings.agentReasoningEffort),
    agentVerbosity: emptyToNull(settings.agentVerbosity),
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

export function buildSubmitPayload(messages: Message[]): {
  messages: Message[];
} {
  return {
    messages,
  };
}
