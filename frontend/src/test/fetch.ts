export type RecordedFetchRequest = {
  bodyText: string;
  contentType: string;
  formData: FormData | null;
  jsonBody: unknown;
  method: string;
  url: string;
};

export type FetchExpectation = {
  method?: string;
  respond:
    | Response
    | ((
        request: Request,
        recorded: RecordedFetchRequest,
      ) => Response | Promise<Response>);
  url: string | RegExp;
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

export function structuredErrorResponse(
  code: string,
  message: string,
  status: number,
  details: Record<string, unknown> = {},
): Response {
  return jsonResponse(
    { error: { code, details, message, request_id: "req_test" } },
    { status },
  );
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

export async function withExpectedFetch<T>(
  expectations: readonly FetchExpectation[],
  run: () => Promise<T>,
): Promise<T> {
  const pending = [...expectations];
  return withMockFetch(
    async (input, init) => {
      const request = await requestFromInput(input, init);
      if (request.signal.aborted) {
        throw (
          request.signal.reason ??
          new DOMException("The operation was aborted", "AbortError")
        );
      }

      const expectation = pending.shift();
      if (!expectation) {
        throw new Error(
          `Unexpected fetch in test: ${request.method} ${request.url}`,
        );
      }
      const expectedMethod = (expectation.method ?? "GET").toUpperCase();
      const urlMatches =
        typeof expectation.url === "string"
          ? request.url === expectation.url
          : expectation.url.test(request.url);
      if (request.method.toUpperCase() !== expectedMethod || !urlMatches) {
        throw new Error(
          `Unexpected fetch in test: ${request.method} ${request.url}; ` +
            `expected ${expectedMethod} ${String(expectation.url)}`,
        );
      }

      const recorded = await captureFetchRequest(request);
      return expectation.respond instanceof Response
        ? expectation.respond
        : expectation.respond(request, recorded);
    },
    async () => {
      const result = await run();
      if (pending.length > 0) {
        throw new Error(
          `Expected fetch was not observed: ${pending
            .map(
              (item) =>
                `${(item.method ?? "GET").toUpperCase()} ${String(item.url)}`,
            )
            .join(", ")}`,
        );
      }
      return result;
    },
  );
}
