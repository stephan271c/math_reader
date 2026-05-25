import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  AgentProvider,
  AgentReasoningEffort,
  LiteLLMChatProvider,
} from "./chat-scope";

type ExtractionProvider = AgentProvider;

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
};

function hasText(value: unknown): boolean {
  return typeof value === "string" && value.trim().length > 0;
}

export function migrateSettingsState(
  persistedState: unknown,
  version: number,
): unknown {
  if (
    version === 0 &&
    persistedState &&
    typeof persistedState === "object" &&
    !hasText((persistedState as Partial<SettingsState>).extractionProvider) &&
    hasText((persistedState as Partial<SettingsState>).extractionApiKey) &&
    hasText((persistedState as Partial<SettingsState>).extractionModel) &&
    hasText((persistedState as Partial<SettingsState>).extractionBaseUrl)
  ) {
    return {
      ...persistedState,
      extractionProvider: "openai" satisfies LiteLLMChatProvider,
    };
  }
  return persistedState;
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
      version: 1,
      migrate: migrateSettingsState,
      // localStorage is used by default
    },
  ),
);
