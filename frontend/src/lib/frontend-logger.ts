import { ApiError } from "@/lib/api/errors";

type ErrorLogMetadata = {
  code?: string;
  error_message: string;
  error_name: string;
  request_id?: string;
  stack?: string;
};

const SENSITIVE_ASSIGNMENT_PATTERN =
  /\b(api[_-]?key|authorization|bearer|password|secret|token|agentApiKey|extraction_api_key)(["']?\s*[:=]\s*)["'][^"']*["']/gi;
const BEARER_PATTERN = /\bBearer\s+[A-Za-z0-9._~+/=-]+/gi;
const OPENAI_STYLE_KEY_PATTERN = /\bsk-[A-Za-z0-9_-]{8,}\b/g;

function sanitizeLogText(text: string): string {
  return text
    .replace(SENSITIVE_ASSIGNMENT_PATTERN, "$1$2[redacted]")
    .replace(BEARER_PATTERN, "Bearer [redacted]")
    .replace(OPENAI_STYLE_KEY_PATTERN, "sk-[redacted]");
}

function errorMetadata(error: unknown): ErrorLogMetadata {
  if (error instanceof ApiError) {
    return {
      error_name: error.name,
      error_message: sanitizeLogText(error.message),
      ...(error.code ? { code: error.code } : {}),
      ...(error.requestId ? { request_id: error.requestId } : {}),
      ...(error.stack ? { stack: sanitizeLogText(error.stack) } : {}),
    };
  }

  if (error instanceof Error) {
    return {
      error_name: error.name,
      error_message: sanitizeLogText(error.message),
      ...(error.stack ? { stack: sanitizeLogText(error.stack) } : {}),
    };
  }

  return {
    error_name: "UnknownError",
    error_message: `Non-Error thrown value (${typeof error})`,
  };
}

export function logApiError(message: string, error: unknown): void {
  console.error(message, errorMetadata(error));
}

export function logStatementNameResolutionFallback(metadata: {
  target_id: string;
  statement_index: number;
  method: string;
  label_normalization_tier: string;
  type_edit_distance: number | null;
  ambiguous: boolean;
}): void {
  console.info("statement_name_resolution_fallback", {
    consumer: "assistant_markdown",
    ...metadata,
  });
}
