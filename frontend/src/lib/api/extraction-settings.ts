import { getExtractionSettings as getExtractionSettingsRequest } from "@/lib/api-client/sdk.gen";
import type { ExtractionSettingsRead } from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type { ExtractionSettingsRead };

export function getExtractionSettings(
  apiUrl: string,
): Promise<ExtractionSettingsRead> {
  return getExtractionSettingsRequest({ client: backendClient(apiUrl) });
}
