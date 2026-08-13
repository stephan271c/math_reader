import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface SettingsState {
  // Browser-owned extraction preference. Provider routes and credentials are
  // backend-owned and must never be persisted in this store.
  extractionChunkLimit?: number;

  /** @deprecated Compatibility no-op; browser model settings are not retained. */
  setAgentSettings: (settings: Record<string, unknown>) => void;

  setExtractionSettings: (
    settings: Pick<SettingsState, "extractionChunkLimit">,
  ) => void;
  reset: () => void;
}

type PersistedSettingsState = Pick<SettingsState, "extractionChunkLimit">;

const initialState: PersistedSettingsState = {
  extractionChunkLimit: undefined,
};

function normalizedChunkLimit(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 1
    ? value
    : undefined;
}

export function migrateSettingsState(persistedState: unknown): unknown {
  if (!persistedState || typeof persistedState !== "object") {
    return initialState;
  }

  const state = persistedState as { extractionChunkLimit?: unknown };
  return {
    extractionChunkLimit: normalizedChunkLimit(state.extractionChunkLimit),
  } satisfies PersistedSettingsState;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      ...initialState,
      setAgentSettings: () => undefined,
      setExtractionSettings: ({ extractionChunkLimit }) =>
        set({
          extractionChunkLimit: normalizedChunkLimit(extractionChunkLimit),
        }),
      reset: () => set(initialState),
    }),
    {
      name: "lg:chat:settings",
      version: 5,
      migrate: migrateSettingsState,
      partialize: (state): PersistedSettingsState => ({
        extractionChunkLimit: state.extractionChunkLimit,
      }),
    },
  ),
);
