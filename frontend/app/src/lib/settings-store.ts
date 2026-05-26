import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  AgentProvider,
  AgentReasoningEffort,
  LiteLLMChatProvider,
} from "./chat-scope";

type ExtractionProvider = AgentProvider;

export const DEFAULT_EXTRACTION_CHUNK_LIMIT = 30000;

export interface SettingsState {
  // Agent LLM Settings
  agentApiKey: string;
  agentModel: string;
  agentProvider: AgentProvider;
  agentBaseUrl: string;
  agentReasoningEffort: AgentReasoningEffort;

  // Extraction LLM Settings
  extractionApiKey: string;
  extractionModel: string;
  extractionProvider: ExtractionProvider;
  extractionBaseUrl: string;
  extractionChunkLimit: number;

  // Actions
  setAgentSettings: (
    settings: Partial<
      Pick<
        SettingsState,
        | "agentApiKey"
        | "agentModel"
        | "agentProvider"
        | "agentBaseUrl"
        | "agentReasoningEffort"
      >
    >,
  ) => void;
  setExtractionSettings: (
    settings: Partial<
      Pick<
        SettingsState,
        | "extractionApiKey"
        | "extractionModel"
        | "extractionProvider"
        | "extractionBaseUrl"
        | "extractionChunkLimit"
      >
    >,
  ) => void;
  reset: () => void;
}

const initialState: Omit<
  SettingsState,
  "setAgentSettings" | "setExtractionSettings" | "reset"
> = {
  agentApiKey: "",
  agentModel: "",
  agentProvider: "",
  agentBaseUrl: "",
  agentReasoningEffort: "",
  extractionApiKey: "",
  extractionModel: "",
  extractionProvider: "",
  extractionBaseUrl: "",
  extractionChunkLimit: DEFAULT_EXTRACTION_CHUNK_LIMIT,
};

function hasText(value: unknown): boolean {
  return typeof value === "string" && value.trim().length > 0;
}

export function migrateSettingsState(
  persistedState: unknown,
  version: number,
): unknown {
  if (!persistedState || typeof persistedState !== "object") {
    return persistedState;
  }

  let migratedState = persistedState as Partial<SettingsState>;

  if (
    version === 0 &&
    !hasText(migratedState.extractionProvider) &&
    hasText(migratedState.extractionApiKey) &&
    hasText(migratedState.extractionModel) &&
    hasText(migratedState.extractionBaseUrl)
  ) {
    migratedState = {
      ...migratedState,
      extractionProvider: "openai" satisfies LiteLLMChatProvider,
    };
  }

  const migratedChunkLimit = migratedState.extractionChunkLimit;
  if (
    version < 2 &&
    (typeof migratedChunkLimit !== "number" ||
      !Number.isFinite(migratedChunkLimit) ||
      migratedChunkLimit < 1)
  ) {
    migratedState = {
      ...migratedState,
      extractionChunkLimit: DEFAULT_EXTRACTION_CHUNK_LIMIT,
    };
  }

  return migratedState;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      ...initialState,
      setAgentSettings: (settings) =>
        set((state) => ({ ...state, ...settings })),
      setExtractionSettings: (settings) =>
        set((state) => ({ ...state, ...settings })),
      reset: () => set(initialState),
    }),
    {
      name: "lg:chat:settings", // name of the item in the storage (must be unique)
      version: 2,
      migrate: migrateSettingsState,
      // localStorage is used by default
    },
  ),
);
