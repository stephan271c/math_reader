"use client";

import { useMemo } from "react";

import { type ExtractionPipelineSettings } from "@/lib/backend-api";
import { useSettingsStore } from "@/lib/settings-store";

export function useExtractionSettings(): ExtractionPipelineSettings {
  const {
    extractionApiKey,
    extractionModel,
    extractionProvider,
    extractionBaseUrl,
    extractionChunkLimit,
    extractionReasoningEffort,
  } = useSettingsStore();

  return useMemo<ExtractionPipelineSettings>(
    () => ({
      apiKey: extractionApiKey,
      model: extractionModel,
      provider: extractionProvider,
      baseUrl: extractionBaseUrl,
      chunkLimit: extractionChunkLimit,
      reasoningEffort: extractionReasoningEffort,
    }),
    [
      extractionApiKey,
      extractionBaseUrl,
      extractionChunkLimit,
      extractionModel,
      extractionProvider,
      extractionReasoningEffort,
    ],
  );
}
