import type { Message } from "@/lib/chat/types";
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
const pendingSelectionValidationErrorBrand: unique symbol = Symbol(
  "PendingSelectionValidationError",
);

type PendingSelectionValidationError = Error & {
  readonly [pendingSelectionValidationErrorBrand]: true;
};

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

function throwPendingSelectionValidationError(message: string): never {
  const error = new Error(message) as PendingSelectionValidationError;
  Object.defineProperty(error, pendingSelectionValidationErrorBrand, {
    enumerable: false,
    value: true,
  });
  throw error;
}

export function isPendingSelectionValidationError(
  error: unknown,
): error is Error {
  return (
    typeof error === "object" &&
    error !== null &&
    pendingSelectionValidationErrorBrand in error
  );
}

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

function finiteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function canonicalizePendingSelectionRect(
  rect: SelectionRect,
  pageIndex: number,
  rectIndex: number,
): SelectionRect {
  if (typeof rect !== "object" || rect === null) {
    throwPendingSelectionValidationError(
      `Pending selection rect ${rectIndex} on page ${pageIndex} must be an object.`,
    );
  }

  const { x0, y0, x1, y1 } = rect;
  if (
    !finiteNumber(x0) ||
    !finiteNumber(y0) ||
    !finiteNumber(x1) ||
    !finiteNumber(y1)
  ) {
    throwPendingSelectionValidationError(
      `Pending selection rect ${rectIndex} on page ${pageIndex} must have finite coordinates.`,
    );
  }

  const width = x1 - x0;
  const height = y1 - y0;
  if (
    width <= 0 ||
    height <= 0 ||
    !Number.isFinite(width) ||
    !Number.isFinite(height)
  ) {
    throwPendingSelectionValidationError(
      `Pending selection rect ${rectIndex} on page ${pageIndex} must have finite positive dimensions.`,
    );
  }

  return { x0, y0, x1, y1 };
}

function canonicalizePendingSelectionPages(
  pages: SelectionPage[],
): SelectionPage[] {
  if (!Array.isArray(pages) || pages.length === 0) {
    throwPendingSelectionValidationError(
      "Pending selection pages must be a non-empty array.",
    );
  }

  return pages.map((page, pageOffset) => {
    if (typeof page !== "object" || page === null) {
      throwPendingSelectionValidationError(
        `Pending selection page ${pageOffset} must be an object.`,
      );
    }

    if (!Number.isInteger(page.page_index) || page.page_index < 0) {
      throwPendingSelectionValidationError(
        `Pending selection page ${pageOffset} must have a non-negative integer page_index.`,
      );
    }

    if (!Array.isArray(page.rects) || page.rects.length === 0) {
      throwPendingSelectionValidationError(
        `Pending selection page ${page.page_index} must have at least one rect.`,
      );
    }

    return {
      page_index: page.page_index,
      rects: page.rects.map((rect, rectIndex) =>
        canonicalizePendingSelectionRect(rect, page.page_index, rectIndex),
      ),
    };
  });
}

export function createPendingSelection<const T extends PendingSelectionInput>(
  input: ExactPendingSelectionInput<T>,
): PendingSelection {
  for (const key of Object.keys(input)) {
    if (!pendingSelectionInputKeys.has(key)) {
      throw new Error(`Unexpected pending selection field: ${key}`);
    }
  }

  const identity = canonicalizePendingSelectionIdentity(input.identity);
  if (typeof input.text !== "string" || input.text.trim().length === 0) {
    throwPendingSelectionValidationError(
      "Pending selection text must contain non-whitespace characters.",
    );
  }
  const pages = canonicalizePendingSelectionPages(input.pages);

  return Object.defineProperty(
    {
      ...input,
      identity,
      pages,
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
  selections: ActiveSelectionRequest[];
  currentPdfName: string | null;
  currentPdfDocumentId: string | null;
  currentPdfPage: CurrentPdfPageContext | null;
  agentModel: string | null;
  agentApiKey: string | null;
  agentProvider: string | null;
  agentBaseUrl: string | null;
  agentReasoningEffort: Exclude<AgentReasoningEffort, ""> | null;
}

export interface AgentSettingsInput {
  agentModel?: string | null;
  agentApiKey?: string | null;
  agentProvider?: string | null;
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

function providerToNull(value: string | null | undefined): string | null {
  const trimmed = value?.trim();
  return trimmed ? trimmed : null;
}

export function buildRunContext(
  projectId: string,
  selections: readonly PendingSelection[],
  currentPdfName: string | null = null,
  currentPdfDocumentId: string | null = null,
  settings: AgentSettingsInput = {},
  currentPdfPage: CurrentPdfPageContext | null = null,
): ChatRunContext {
  return buildRunContextFromBackendSelections(
    projectId,
    backendSelectionsForChat(selections),
    currentPdfName,
    currentPdfDocumentId,
    settings,
    currentPdfPage,
  );
}

export function buildRunContextFromBackendSelections(
  projectId: string,
  selections: readonly ActiveSelectionRequest[],
  currentPdfName: string | null = null,
  currentPdfDocumentId: string | null = null,
  settings: AgentSettingsInput = {},
  currentPdfPage: CurrentPdfPageContext | null = null,
): ChatRunContext {
  return {
    project_id: projectId,
    selections: structuredClone([...selections]),
    currentPdfName: blankToNull(currentPdfName),
    currentPdfDocumentId: blankToNull(currentPdfDocumentId),
    currentPdfPage: currentPdfPage ? structuredClone(currentPdfPage) : null,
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
  selections: ActiveSelectionRequest[],
): Message {
  return {
    id,
    role: "user",
    parts: [{ type: "text", text: content }],
    metadata: {
      backend_message_id: id,
      ...(selections.length > 0 ? { selections } : {}),
    },
  };
}

export function backendSelectionsForChat(
  selections: readonly PendingSelection[],
): ActiveSelectionRequest[] {
  return selections.map((selection) => {
    if (selection.identity.type !== "backend") {
      throw new Error(
        "Pending chat selections must have a backend document identity.",
      );
    }

    const { identity, ...activeSelection } = selection;
    return {
      ...activeSelection,
      document_id: identity.backendDocumentId,
    };
  });
}
