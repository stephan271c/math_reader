import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { AgentProvider, AgentReasoningEffort } from "@/lib/chat/scope";

type ExtractionProvider = AgentProvider;
type ExtractionReasoningEffort = AgentReasoningEffort;

export interface SettingsState {
  // Agent LLM Settings
  agentApiKey: string;
  agentModel: string;
  agentProvider: AgentProvider;
  agentBaseUrl: string;
  agentReasoningEffort: AgentReasoningEffort;

  // Extraction LLM Settings
  extractionApiKey?: string;
  extractionModel?: string;
  extractionProvider?: ExtractionProvider;
  extractionBaseUrl?: string;
  extractionChunkLimit?: number;
  extractionReasoningEffort?: ExtractionReasoningEffort;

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
        | "extractionReasoningEffort"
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
  extractionApiKey: undefined,
  extractionModel: undefined,
  extractionProvider: undefined,
  extractionBaseUrl: undefined,
  extractionChunkLimit: undefined,
  extractionReasoningEffort: undefined,
};

function extractionOverrideText(value: unknown): string | undefined {
  return typeof value === "string" && value.trim().length > 0
    ? value
    : undefined;
}

function normalizeExtractionSettingsUpdate(
  settings: Parameters<SettingsState["setExtractionSettings"]>[0],
): Parameters<SettingsState["setExtractionSettings"]>[0] {
  return {
    ...(Object.hasOwn(settings, "extractionApiKey")
      ? {
          extractionApiKey: extractionOverrideText(settings.extractionApiKey),
        }
      : {}),
    ...(Object.hasOwn(settings, "extractionBaseUrl")
      ? {
          extractionBaseUrl: extractionOverrideText(settings.extractionBaseUrl),
        }
      : {}),
    ...(Object.hasOwn(settings, "extractionChunkLimit")
      ? {
          extractionChunkLimit:
            typeof settings.extractionChunkLimit === "number" &&
            Number.isFinite(settings.extractionChunkLimit) &&
            settings.extractionChunkLimit >= 1
              ? settings.extractionChunkLimit
              : undefined,
        }
      : {}),
    ...(Object.hasOwn(settings, "extractionModel")
      ? {
          extractionModel: extractionOverrideText(settings.extractionModel),
        }
      : {}),
    ...(Object.hasOwn(settings, "extractionProvider")
      ? {
          extractionProvider: extractionOverrideText(
            settings.extractionProvider,
          ) as ExtractionProvider | undefined,
        }
      : {}),
    ...(Object.hasOwn(settings, "extractionReasoningEffort")
      ? {
          extractionReasoningEffort: extractionOverrideText(
            settings.extractionReasoningEffort,
          ) as ExtractionReasoningEffort | undefined,
        }
      : {}),
  };
}

export function migrateSettingsState(
  persistedState: unknown,
  version: number,
): unknown {
  if (!persistedState || typeof persistedState !== "object") {
    return persistedState;
  }

  const migratedState = persistedState as Partial<SettingsState>;
  const migratedChunkLimit = migratedState.extractionChunkLimit;

  return {
    ...migratedState,
    extractionApiKey: extractionOverrideText(migratedState.extractionApiKey),
    extractionBaseUrl: extractionOverrideText(migratedState.extractionBaseUrl),
    extractionChunkLimit:
      version < 4 && migratedChunkLimit === 30000
        ? undefined
        : typeof migratedChunkLimit === "number" &&
            Number.isFinite(migratedChunkLimit) &&
            migratedChunkLimit >= 1
          ? migratedChunkLimit
          : undefined,
    extractionModel: extractionOverrideText(migratedState.extractionModel),
    extractionProvider: extractionOverrideText(
      migratedState.extractionProvider,
    ) as ExtractionProvider | undefined,
    extractionReasoningEffort: extractionOverrideText(
      migratedState.extractionReasoningEffort,
    ) as ExtractionReasoningEffort | undefined,
  };
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      ...initialState,
      setAgentSettings: (settings) =>
        set((state) => ({ ...state, ...settings })),
      setExtractionSettings: (settings) =>
        set((state) => ({
          ...state,
          ...normalizeExtractionSettingsUpdate(settings),
        })),
      reset: () => set(initialState),
    }),
    {
      name: "lg:chat:settings", // name of the item in the storage (must be unique)
      version: 4,
      migrate: migrateSettingsState,
      // localStorage is used by default
    },
  ),
);
