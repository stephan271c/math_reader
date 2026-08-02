import { createClient, type Client } from "@/lib/api-client/client";
import { toApiErrorWithStatus } from "@/lib/api/errors";

const BACKEND_REQUEST_FALLBACK = "Backend request failed";

/**
 * Creates an isolated generated client for one backend origin.
 *
 * Keeping the origin on the client avoids mutating the generated singleton,
 * which is important when server requests or tests use multiple API origins.
 */
export function backendClient(apiUrl: string): Client {
  const client = createClient({ baseUrl: apiUrl, throwOnError: true });
  client.interceptors.error.use((error, response) =>
    toApiErrorWithStatus(error, BACKEND_REQUEST_FALLBACK, response?.status),
  );
  return client;
}

export async function responseData<T>(
  request: Promise<{ data: T }>,
): Promise<T> {
  return (await request).data;
}
