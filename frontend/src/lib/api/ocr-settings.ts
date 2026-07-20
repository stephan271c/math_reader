import {
  getOcrSettings as getOcrSettingsRequest,
  updateOcrSettings as updateOcrSettingsRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  OcrSettingsStatus,
  UpdateOcrSettingsData,
} from "@/lib/api-client/types.gen";
import { toApiError } from "@/lib/api/errors";

export type OcrPreference = UpdateOcrSettingsData["body"];
export type { OcrSettingsStatus };

export async function getOcrSettings(
  apiUrl: string,
  options: Pick<RequestInit, "signal"> = {},
): Promise<OcrSettingsStatus> {
  try {
    return await getOcrSettingsRequest({
      baseUrl: apiUrl,
      throwOnError: true,
      ...options,
    });
  } catch (error) {
    throw toApiError(error, "Failed to load OCR settings");
  }
}

export async function updateOcrSettings(
  apiUrl: string,
  preference: OcrPreference,
): Promise<OcrSettingsStatus> {
  try {
    return await updateOcrSettingsRequest({
      baseUrl: apiUrl,
      body: preference,
      throwOnError: true,
    });
  } catch (error) {
    throw toApiError(error, "Failed to save OCR settings");
  }
}
