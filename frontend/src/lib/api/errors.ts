import type { ErrorResponse } from "@/lib/api-client/types.gen";

type ApiErrorOptions = {
  cause?: unknown;
  code?: string;
  details?: Record<string, unknown>;
  requestId?: string;
  status?: number;
};

export class ApiError extends Error {
  code?: string;
  details?: Record<string, unknown>;
  requestId?: string;
  status?: number;

  constructor(message: string, options: ApiErrorOptions = {}) {
    super(message);
    this.name = "ApiError";
    this.code = options.code;
    this.details = options.details;
    this.requestId = options.requestId;
    this.status = options.status;
    if (options.cause !== undefined) {
      this.cause = options.cause;
    }
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function isErrorResponse(value: unknown): value is ErrorResponse {
  if (!isRecord(value) || !isRecord(value.error)) {
    return false;
  }
  const { error } = value;
  return (
    typeof error.code === "string" &&
    typeof error.message === "string" &&
    typeof error.request_id === "string" &&
    (error.details === undefined || isRecord(error.details))
  );
}

function isAbortError(value: unknown): value is { name: "AbortError" } {
  return isRecord(value) && value.name === "AbortError";
}

function unknownMessage(error: unknown, fallback: string): string {
  if (typeof error === "string" && error) {
    return error;
  }
  try {
    const serialized = JSON.stringify(error);
    return serialized ? `${fallback}: ${serialized}` : fallback;
  } catch {
    return fallback;
  }
}

export function toApiError(error: unknown, fallback: string): Error {
  if (error instanceof ApiError) {
    return error;
  }
  if (isAbortError(error)) {
    const abortError = new Error("The chat request was aborted.");
    abortError.name = "AbortError";
    return abortError;
  }
  if (isErrorResponse(error)) {
    return new ApiError(error.error.message, {
      cause: error,
      code: error.error.code,
      details: error.error.details,
      requestId: error.error.request_id,
    });
  }
  if (error instanceof Error) {
    return error;
  }
  return new ApiError(unknownMessage(error, fallback), { cause: error });
}

export function toApiErrorWithStatus(
  error: unknown,
  fallback: string,
  status?: number,
): Error {
  const apiError = toApiError(error, fallback);
  if (status === undefined || apiError.name === "AbortError") {
    return apiError;
  }
  if (apiError instanceof ApiError) {
    apiError.status = status;
    return apiError;
  }
  return new ApiError(apiError.message, {
    cause: error,
    status,
  });
}

export function isApiErrorCode(error: unknown, code: string): boolean {
  if (error instanceof ApiError) {
    return error.code === code;
  }
  return isErrorResponse(error) && error.error.code === code;
}

export function isApiErrorStatus(error: unknown, status: number): boolean {
  return error instanceof ApiError && error.status === status;
}
