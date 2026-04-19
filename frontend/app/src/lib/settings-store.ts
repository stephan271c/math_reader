import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  AgentReasoningEffort,
  AgentVerbosity,
} from "./chat-scope";

export interface SettingsState {
  // Agent LLM Settings
  agentApiKey: string;
  agentModel: string;
  agentBaseUrl: string;
  agentReasoningEffort: AgentReasoningEffort;
  agentVerbosity: AgentVerbosity;

  // Extraction LLM Settings
  extractionApiKey: string;
  extractionModel: string;
  extractionBaseUrl: string;

  // Actions
  setAgentSettings: (
    settings: Partial<
      Pick<
        SettingsState,
        | "agentApiKey"
        | "agentModel"
        | "agentBaseUrl"
        | "agentReasoningEffort"
        | "agentVerbosity"
      >
    >,
  ) => void;
  setExtractionSettings: (
    settings: Partial<
      Pick<
        SettingsState,
        "extractionApiKey" | "extractionModel" | "extractionBaseUrl"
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
  agentBaseUrl: "",
  agentReasoningEffort: "",
  agentVerbosity: "",
  extractionApiKey: "",
  extractionModel: "",
  extractionBaseUrl: "",
};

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
      // localStorage is used by default
    },
  ),
);
