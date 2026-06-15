import type { Message } from "@/lib/chat-types";
import type {
  ActiveSelectionRequest,
  SelectionDebugMetrics,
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

export interface PendingSelection extends ActiveSelectionRequest {
  pages: SelectionPage[];
  // Resolved OCR markdown text, enriched with client-side alignment metadata.
  text: string;
  sentence_indices?: number[];
  source_offsets?: { start: number | null; end: number | null };
  debug_metrics?: SelectionDebugMetrics | null;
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
  [key: string]: unknown;
  project_id: string;
  selection: PendingSelection | null;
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

export function selectionDocumentTitle(
  selection: Pick<ActiveSelectionRequest, "document_id" | "document_title">,
  documents: SelectionDocumentTitleSource[] = [],
): string {
  const title = selection.document_title?.trim();
  if (title) {
    return title;
  }

  const projectTitle = documents
    .find((document) => document.id === selection.document_id)
    ?.title?.trim();
  return projectTitle || selection.document_id;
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
    selection,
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
  selection: PendingSelection | null,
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

export function buildSubmitPayload(messages: Message[]): {
  messages: Message[];
} {
  return {
    messages,
  };
}
