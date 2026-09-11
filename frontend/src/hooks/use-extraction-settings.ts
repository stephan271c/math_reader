"use client";

import { useShallow } from "zustand/react/shallow";

import { type ExtractionPipelineSettings } from "@/lib/api/backend";
import { useSettingsStore } from "@/lib/settings-store";

export function useExtractionSettings(): ExtractionPipelineSettings {
  return useSettingsStore(
    useShallow((state): ExtractionPipelineSettings => ({
      ...(state.extractionChunkLimit !== undefined
        ? { chunkLimit: state.extractionChunkLimit }
        : {}),
      ...(state.extractionConcurrency !== undefined
        ? { concurrency: state.extractionConcurrency }
        : {}),
    })),
  );
}
