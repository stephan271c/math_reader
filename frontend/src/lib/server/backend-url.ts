import "server-only";

import { DEFAULT_API_URL, normalizeApiUrl } from "@/lib/chat/config";

export function serverBackendUrl(
  configuredApiUrl = process.env.MATH_READER_INTERNAL_API_URL,
  nodeEnv = process.env.NODE_ENV,
  publicApiUrl = DEFAULT_API_URL,
): string {
  if (!configuredApiUrl?.trim()) {
    if (nodeEnv === "production") {
      throw new Error(
        "MATH_READER_INTERNAL_API_URL is required in production and must be an absolute HTTP(S) URL reachable by the Next.js server.",
      );
    }
    return publicApiUrl;
  }

  return normalizeApiUrl(configuredApiUrl, "MATH_READER_INTERNAL_API_URL");
}
