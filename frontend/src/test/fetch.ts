export type RecordedFetchRequest = {
  bodyText: string;
  contentType: string;
  formData: FormData | null;
  jsonBody: unknown;
  method: string;
  url: string;
};

export function jsonResponse(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), {
    ...init,
    headers: {
      "content-type": "application/json",
      ...init.headers,
    },
  });
}

export async function requestFromInput(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<Request> {
  return input instanceof Request ? input : new Request(input, init);
}

export async function captureFetchRequest(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<RecordedFetchRequest> {
  const request = await requestFromInput(input, init);
  const clone = request.clone();
  const contentType = clone.headers.get("content-type") ?? "";
  const bodyText = contentType.includes("multipart/form-data")
    ? ""
    : await clone.text();
  return {
    bodyText,
    contentType,
    formData: contentType.includes("multipart/form-data")
      ? await clone.formData()
      : null,
    jsonBody: bodyText ? JSON.parse(bodyText) : undefined,
    method: request.method,
    url: request.url,
  };
}

export async function withMockFetch<T>(
  handler: typeof globalThis.fetch,
  run: () => Promise<T>,
): Promise<T> {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = handler;
  try {
    return await run();
  } finally {
    globalThis.fetch = originalFetch;
  }
}
