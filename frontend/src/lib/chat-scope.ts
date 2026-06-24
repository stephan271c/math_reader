import type { Message } from "@/lib/chat-types";
import type {
  ActiveSelectionRequest,
  ActiveSelectionExpansionRequest,
  SelectionDebugMetrics,
  SelectionStatementInput,
} from "@/lib/api-client/types.gen";

export type AgentReasoningEffort =
  | ""
  | "default"
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh";
export const LITELLM_CHAT_PROVIDERS = [
  "zai",
  "openai",
  "openai_like",
  "bytez",
  "xai",
  "custom_openai",
  "text-completion-openai",
  "cohere",
  "cohere_chat",
  "clarifai",
  "anthropic",
  "anthropic_text",
  "replicate",
  "huggingface",
  "together_ai",
  "datarobot",
  "helicone",
  "openrouter",
  "cometapi",
  "vertex_ai",
  "vertex_ai_beta",
  "gemini",
  "ai21",
  "baseten",
  "azure",
  "azure_text",
  "azure_ai",
  "sagemaker",
  "sagemaker_chat",
  "sagemaker_nova",
  "bedrock",
  "vllm",
  "nlp_cloud",
  "petals",
  "oobabooga",
  "ollama",
  "ollama_chat",
  "deepinfra",
  "perplexity",
  "mistral",
  "groq",
  "gigachat",
  "nvidia_nim",
  "cerebras",
  "ai21_chat",
  "volcengine",
  "codestral",
  "text-completion-codestral",
  "deepseek",
  "sambanova",
  "maritalk",
  "cloudflare",
  "fireworks_ai",
  "friendliai",
  "watsonx",
  "watsonx_text",
  "triton",
  "predibase",
  "databricks",
  "empower",
  "github",
  "custom",
  "litellm_proxy",
  "hosted_vllm",
  "llamafile",
  "lm_studio",
  "galadriel",
  "gradient_ai",
  "github_copilot",
  "chatgpt",
  "novita",
  "meta_llama",
  "featherless_ai",
  "nscale",
  "nebius",
  "dashscope",
  "moonshot",
  "publicai",
  "v0",
  "heroku",
  "oci",
  "morph",
  "lambda_ai",
  "vercel_ai_gateway",
  "wandb",
  "ovhcloud",
  "lemonade",
  "docker_model_runner",
  "amazon_nova",
] as const;
export type LiteLLMChatProvider = (typeof LITELLM_CHAT_PROVIDERS)[number];
export type AgentProvider = "" | LiteLLMChatProvider;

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

export type PendingSelectionDocumentIdentity =
  | {
      type: "backend";
      backendDocumentId: string;
      viewerDocumentId: string;
    }
  | {
      type: "viewer";
      viewerDocumentId: string;
    };

const pendingSelectionBrand: unique symbol = Symbol("PendingSelection");

export interface PendingSelectionInput {
  identity: PendingSelectionDocumentIdentity;
  document_title?: string | null;
  pages: SelectionPage[];
  raw_pdf_text?: string | null;
  selection_expansion?: ActiveSelectionExpansionRequest | null;
  // Resolved OCR markdown text, enriched with client-side alignment metadata.
  text: string;
  sentence_indices?: number[];
  source_offsets?: { start: number | null; end: number | null };
  statements?: SelectionStatementInput[] | null;
  debug_metrics?: SelectionDebugMetrics | null;
}

export interface PendingSelection extends PendingSelectionInput {
  readonly [pendingSelectionBrand]: true;
}

type ExactPendingSelectionInput<T extends PendingSelectionInput> = T &
  Record<Exclude<keyof T, keyof PendingSelectionInput>, never>;

const pendingSelectionInputKeys = new Set<string>([
  "identity",
  "document_title",
  "pages",
  "raw_pdf_text",
  "selection_expansion",
  "text",
  "sentence_indices",
  "source_offsets",
  "statements",
  "debug_metrics",
]);

const viewerPendingSelectionIdentityKeys = new Set<string>([
  "type",
  "viewerDocumentId",
]);

const backendPendingSelectionIdentityKeys = new Set<string>([
  "type",
  "backendDocumentId",
  "viewerDocumentId",
]);

function unexpectedPendingSelectionIdentityType(identityType: unknown): never {
  throw new Error(
    `Unexpected pending selection identity type: ${String(identityType)}`,
  );
}

function pendingSelectionIdentityKeys(
  identity: PendingSelectionDocumentIdentity,
): Set<string> {
  const identityType = identity.type as unknown;

  switch (identity.type) {
    case "backend":
      return backendPendingSelectionIdentityKeys;
    case "viewer":
      return viewerPendingSelectionIdentityKeys;
    default:
      return unexpectedPendingSelectionIdentityType(identityType);
  }
}

function validatePendingSelectionIdentity(
  identity: PendingSelectionDocumentIdentity,
): void {
  const allowedKeys = pendingSelectionIdentityKeys(identity);

  for (const key of Object.keys(identity)) {
    if (!allowedKeys.has(key)) {
      throw new Error(`Unexpected pending selection identity field: ${key}`);
    }
  }
}

function canonicalizePendingSelectionIdentity(
  identity: PendingSelectionDocumentIdentity,
): PendingSelectionDocumentIdentity {
  validatePendingSelectionIdentity(identity);
  const identityType = identity.type as unknown;

  switch (identity.type) {
    case "backend":
      return {
        type: "backend",
        backendDocumentId: identity.backendDocumentId,
        viewerDocumentId: identity.viewerDocumentId,
      };
    case "viewer":
      return {
        type: "viewer",
        viewerDocumentId: identity.viewerDocumentId,
      };
    default:
      return unexpectedPendingSelectionIdentityType(identityType);
  }
}

export function createPendingSelection<const T extends PendingSelectionInput>(
  input: ExactPendingSelectionInput<T>,
): PendingSelection {
  for (const key of Object.keys(input)) {
    if (!pendingSelectionInputKeys.has(key)) {
      throw new Error(`Unexpected pending selection field: ${key}`);
    }
  }

  return Object.defineProperty(
    {
      ...input,
      identity: canonicalizePendingSelectionIdentity(input.identity),
    },
    pendingSelectionBrand,
    {
      enumerable: false,
      value: true,
    },
  ) as unknown as PendingSelection;
}

function toPendingSelectionInput(
  selection: PendingSelection,
): PendingSelectionInput {
  return { ...selection };
}

export interface ResolvedPendingSelectionData {
  pages?: SelectionPage[] | null;
  raw_pdf_text?: string | null;
  selection_expansion?: ActiveSelectionExpansionRequest | null;
  text: string;
  sentence_indices?: number[];
  source_offsets?: { start: number | null; end: number | null };
  statements?: SelectionStatementInput[] | null;
  debug_metrics?: SelectionDebugMetrics | null;
}

export function reidentifyPendingSelection(
  selection: PendingSelection,
  identity: PendingSelectionDocumentIdentity,
): PendingSelection {
  return createPendingSelection({
    ...toPendingSelectionInput(selection),
    identity,
  });
}

export function applyResolvedPendingSelectionData(
  selection: PendingSelection,
  resolved: ResolvedPendingSelectionData,
): PendingSelection {
  return createPendingSelection({
    ...toPendingSelectionInput(selection),
    pages: resolved.pages ?? selection.pages,
    text: resolved.text,
    ...(resolved.raw_pdf_text !== undefined
      ? { raw_pdf_text: resolved.raw_pdf_text }
      : {}),
    ...(resolved.sentence_indices !== undefined
      ? { sentence_indices: resolved.sentence_indices }
      : {}),
    ...(resolved.source_offsets !== undefined
      ? { source_offsets: resolved.source_offsets }
      : {}),
    ...(resolved.statements !== undefined
      ? { statements: resolved.statements }
      : {}),
    ...(resolved.selection_expansion !== undefined
      ? { selection_expansion: resolved.selection_expansion }
      : {}),
    ...(resolved.debug_metrics !== undefined
      ? { debug_metrics: resolved.debug_metrics }
      : {}),
  });
}

export interface SelectionDocumentTitleSource {
  id: string;
  title?: string | null;
}

export interface CurrentPdfPageContext {
  document_id: string;
  page_index: number;
  page_number: number;
}

export interface ChatRunContext {
  project_id: string;
  selection: ActiveSelectionRequest | null;
  currentPdfName?: string | null;
  currentPdfDocumentId?: string | null;
  currentPdfPage?: CurrentPdfPageContext | null;
  agentModel: string | null;
  agentApiKey: string | null;
  agentProvider: LiteLLMChatProvider | null;
  agentBaseUrl: string | null;
  agentReasoningEffort: Exclude<AgentReasoningEffort, ""> | null;
}

export interface AgentSettingsInput {
  agentModel?: string | null;
  agentApiKey?: string | null;
  agentProvider?: AgentProvider | string | null;
  agentBaseUrl?: string | null;
  agentReasoningEffort?: AgentReasoningEffort;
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

function documentTitleFromId(
  documentId: string,
  documentTitle: string | null | undefined,
  documents: SelectionDocumentTitleSource[] = [],
): string {
  const title = documentTitle?.trim();
  if (title) {
    return title;
  }

  const projectTitle = documents
    .find((document) => document.id === documentId)
    ?.title?.trim();
  return projectTitle || documentId;
}

export function selectionDocumentTitle(
  selection: Pick<ActiveSelectionRequest, "document_id" | "document_title">,
  documents: SelectionDocumentTitleSource[] = [],
): string {
  return documentTitleFromId(
    selection.document_id,
    selection.document_title,
    documents,
  );
}

export function pendingSelectionDocumentTitle(
  selection: PendingSelection,
  documents: SelectionDocumentTitleSource[] = [],
): string {
  return documentTitleFromId(
    selection.identity.type === "backend"
      ? selection.identity.backendDocumentId
      : selection.identity.viewerDocumentId,
    selection.document_title,
    documents,
  );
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

function providerToNull(
  value: AgentProvider | string | null | undefined,
): LiteLLMChatProvider | null {
  const trimmed = value?.trim() as AgentProvider | undefined;
  return trimmed ? (trimmed as LiteLLMChatProvider) : null;
}

export function buildRunContext(
  projectId: string,
  selection: PendingSelection | null,
  currentPdfName: string | null = null,
  currentPdfDocumentId: string | null = null,
  settings: AgentSettingsInput = {},
  currentPdfPage: CurrentPdfPageContext | null = null,
): ChatRunContext {
  return {
    project_id: projectId,
    selection: backendSelectionForChat(selection),
    currentPdfName: blankToNull(currentPdfName),
    currentPdfDocumentId: blankToNull(currentPdfDocumentId),
    currentPdfPage,
    agentModel: blankToNull(settings.agentModel),
    agentApiKey: blankToNull(settings.agentApiKey),
    agentProvider: providerToNull(settings.agentProvider),
    agentBaseUrl: blankToNull(settings.agentBaseUrl),
    agentReasoningEffort: emptyToNull(settings.agentReasoningEffort),
  };
}

export function buildHumanMessage(
  id: string,
  content: string,
  selection: ActiveSelectionRequest | null,
): Message {
  return {
    id,
    role: "user",
    parts: [{ type: "text", text: content }],
    metadata: {
      backend_message_id: id,
      ...(selection ? { selection } : {}),
    },
  };
}

export function backendSelectionForChat(
  selection: PendingSelection | null,
): ActiveSelectionRequest | null {
  if (!selection || selection.identity.type !== "backend") {
    return null;
  }

  const { identity, ...activeSelection } = selection;
  const documentId = identity.backendDocumentId;
  return {
    ...activeSelection,
    document_id: documentId,
  };
}

export function highlightTargetForPendingSelection(
  selection: PendingSelection,
):
  | { type: "backend"; backendDocumentId: string }
  | { type: "viewer"; viewerDocumentId: string } {
  return selection.identity.type === "backend"
    ? {
        type: "backend",
        backendDocumentId: selection.identity.backendDocumentId,
      }
    : {
        type: "viewer",
        viewerDocumentId: selection.identity.viewerDocumentId,
      };
}
