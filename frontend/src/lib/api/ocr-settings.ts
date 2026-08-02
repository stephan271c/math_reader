import type {
  OcrSettingsStatus,
  UpdateOcrSettingsData,
} from "@/lib/api-client/types.gen";

export type OcrPreference = UpdateOcrSettingsData["body"];
export type { OcrSettingsStatus };
