"use client";

import { useMemo } from "react";

import { type ExtractionPipelineSettings } from "@/lib/backend-api";
import { useSettingsStore } from "@/lib/settings-store";

export function useExtractionSettings(): ExtractionPipelineSettings {
  const { extractionApiKey, extractionModel, extractionBaseUrl } =
    useSettingsStore();

  return useMemo<ExtractionPipelineSettings>(
    () => ({
      apiKey: extractionApiKey,
      model: extractionModel,
      baseUrl: extractionBaseUrl,
    }),
    [extractionApiKey, extractionBaseUrl, extractionModel],
  );
}
