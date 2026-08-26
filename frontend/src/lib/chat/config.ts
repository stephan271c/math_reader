export const LOCAL_API_URL = "http://localhost:8000";

export function normalizeApiUrl(
  configuredApiUrl: string,
  variableName: string,
): string {
  let parsed: URL;
  try {
    parsed = new URL(configuredApiUrl.trim());
  } catch {
    throw new Error(`${variableName} must be an absolute HTTP(S) URL.`);
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`${variableName} must use the http: or https: protocol.`);
  }
  if (parsed.username || parsed.password) {
    throw new Error(`${variableName} must not contain credentials.`);
  }
  if (
    parsed.search ||
    parsed.hash ||
    parsed.href.includes("?") ||
    parsed.href.includes("#")
  ) {
    throw new Error(`${variableName} must not contain a query or fragment.`);
  }

  parsed.pathname = parsed.pathname.replace(/\/+$/, "");
  return parsed.toString().replace(/\/(?=[?#]|$)/, "");
}

export function resolvePublicApiUrl(
  configuredApiUrl = process.env.NEXT_PUBLIC_API_URL,
  nodeEnv = process.env.NODE_ENV,
): string {
  if (!configuredApiUrl?.trim()) {
    if (nodeEnv === "production") {
      throw new Error(
        "NEXT_PUBLIC_API_URL is required in production and must be an absolute HTTP(S) URL.",
      );
    }
    return LOCAL_API_URL;
  }

  return normalizeApiUrl(configuredApiUrl, "NEXT_PUBLIC_API_URL");
}

export const DEFAULT_API_URL = resolvePublicApiUrl();

export const DEFAULT_ASSISTANT_ID =
  process.env.NEXT_PUBLIC_ASSISTANT_ID || "pdf_chat";
