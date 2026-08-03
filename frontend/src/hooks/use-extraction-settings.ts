"use client";

import { useShallow } from "zustand/react/shallow";

import { type ExtractionPipelineSettings } from "@/lib/api/backend";
import { useSettingsStore } from "@/lib/settings-store";

export function useExtractionSettings(): ExtractionPipelineSettings {
  return useSettingsStore(
    useShallow((state): ExtractionPipelineSettings => ({
      ...(state.extractionApiKey ? { apiKey: state.extractionApiKey } : {}),
      ...(state.extractionBaseUrl ? { baseUrl: state.extractionBaseUrl } : {}),
      ...(state.extractionChunkLimit !== undefined
        ? { chunkLimit: state.extractionChunkLimit }
        : {}),
      ...(state.extractionModel ? { model: state.extractionModel } : {}),
      ...(state.extractionProvider
        ? { provider: state.extractionProvider }
        : {}),
      ...(state.extractionReasoningEffort
        ? { reasoningEffort: state.extractionReasoningEffort }
        : {}),
    })),
  );
}
