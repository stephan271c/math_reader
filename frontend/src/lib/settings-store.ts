import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface SettingsState {
  // Browser-owned extraction preferences. Provider routes and credentials are
  // backend-owned and must never be persisted in this store.
  extractionChunkLimit?: number;
  extractionConcurrency?: number;

  setExtractionSettings: (settings: PersistedSettingsState) => void;
  reset: () => void;
}

type PersistedSettingsState = Pick<
  SettingsState,
  "extractionChunkLimit" | "extractionConcurrency"
>;

const initialState: PersistedSettingsState = {
  extractionChunkLimit: undefined,
  extractionConcurrency: undefined,
};

function normalizedChunkLimit(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 1
    ? value
    : undefined;
}

export function normalizePersistedSettingsState(
  persistedState: unknown,
): PersistedSettingsState {
  if (!persistedState || typeof persistedState !== "object") {
    return initialState;
  }

  const state = persistedState as {
    extractionChunkLimit?: unknown;
    extractionConcurrency?: unknown;
  };
  return {
    extractionChunkLimit: normalizedChunkLimit(state.extractionChunkLimit),
    extractionConcurrency: normalizedConcurrency(state.extractionConcurrency),
  } satisfies PersistedSettingsState;
}

function normalizedConcurrency(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 1
    ? value
    : undefined;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      ...initialState,
      setExtractionSettings: (settings) =>
        set({
          ...("extractionChunkLimit" in settings
            ? {
                extractionChunkLimit: normalizedChunkLimit(
                  settings.extractionChunkLimit,
                ),
              }
            : {}),
          ...("extractionConcurrency" in settings
            ? {
                extractionConcurrency: normalizedConcurrency(
                  settings.extractionConcurrency,
                ),
              }
            : {}),
        }),
      reset: () => set(initialState),
    }),
    {
      name: "lg:chat:settings",
      version: 1,
      merge: (persistedState, currentState) => ({
        ...currentState,
        ...normalizePersistedSettingsState(persistedState),
      }),
      partialize: (state): PersistedSettingsState => ({
        extractionChunkLimit: state.extractionChunkLimit,
        extractionConcurrency: state.extractionConcurrency,
      }),
    },
  ),
);
