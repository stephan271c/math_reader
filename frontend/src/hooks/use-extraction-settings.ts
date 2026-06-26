"use client";

import { useShallow } from "zustand/react/shallow";

import { type ExtractionPipelineSettings } from "@/lib/backend-api";
import { useSettingsStore } from "@/lib/settings-store";

export function useExtractionSettings(): ExtractionPipelineSettings {
  return useSettingsStore(
    useShallow(
      (state): ExtractionPipelineSettings => ({
        apiKey: state.extractionApiKey,
        model: state.extractionModel,
        provider: state.extractionProvider,
        baseUrl: state.extractionBaseUrl,
        chunkLimit: state.extractionChunkLimit,
        reasoningEffort: state.extractionReasoningEffort,
      }),
    ),
  );
}
