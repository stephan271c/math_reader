import type { Page, Request, Route } from "@playwright/test";

import { reportBrowserContractViolation } from "./browser-contract";

export const API_ORIGIN = new URL(
  process.env.PLAYWRIGHT_API_ORIGIN ?? "http://localhost:8000",
).origin;

export const corsHeaders = {
  "access-control-allow-headers": "content-type, if-none-match",
  "access-control-allow-methods": "GET,POST,PUT,PATCH,DELETE,OPTIONS",
  "access-control-allow-origin": "*",
  "access-control-expose-headers": "etag, x-resumable-stream-id",
};

export type MockApiContext = {
  method: string;
  path: string;
  request: Request;
  route: Route;
  url: URL;
};

export type MockApiHandler = (context: MockApiContext) => Promise<boolean>;

const observationRevisionSources = new WeakMap<
  Page,
  Array<Readonly<Partial<Record<string, number>>>>
>();
const observationMockInstalled = new WeakSet<Page>();
const observationRunningThreads = new WeakMap<Page, ReadonlySet<string>>();

export async function installIdleChatObservationMock(
  page: Page,
  canonicalRevisions: Readonly<Partial<Record<string, number>>> = {},
  runningThreadIds?: ReadonlySet<string>,
) {
  if (runningThreadIds) observationRunningThreads.set(page, runningThreadIds);
  const sources = observationRevisionSources.get(page) ?? [];
  sources.push(canonicalRevisions);
  observationRevisionSources.set(page, sources);
  if (observationMockInstalled.has(page)) return;
  observationMockInstalled.add(page);
  const bindingName = "__mathReaderTestCanonicalRevision";
  await page.exposeFunction(bindingName, (threadId: string) => ({
    revision: Math.max(
      0,
      ...sources.map((revisions) => revisions[threadId] ?? 0),
    ),
    running: observationRunningThreads.get(page)?.has(threadId) ?? false,
  }));
  await page.addInitScript((readRevisionBindingName) => {
    const originalFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      const match = /^\/api\/v1\/chat\/threads\/([^/]+)\/observation$/.exec(
        url.pathname,
      );
      if (request.method !== "GET" || !match) {
        return originalFetch(input, init);
      }

      const threadId = decodeURIComponent(match[1]!);
      const readCanonicalRevision = (
        window as unknown as Record<
          string,
          (threadId: string) => Promise<{ revision: number; running: boolean }>
        >
      )[readRevisionBindingName]!;
      const canonicalRevision = await readCanonicalRevision(threadId);
      const encoder = new TextEncoder();
      let closeStream = () => {};
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          let lastRevision = canonicalRevision.revision;
          let lastRunning = canonicalRevision.running;
          let closed = false;
          let readingRevision = false;
          const followups = new Set<number>();
          const enqueueObservation = (
            activity: "idle" | "running",
            revision: number,
          ) => {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({
                  activity,
                  canonical_revision: revision,
                })}\n\n`,
              ),
            );
          };
          enqueueObservation(lastRunning ? "running" : "idle", lastRevision);
          const interval = window.setInterval(() => {
            if (closed || readingRevision) return;
            readingRevision = true;
            void readCanonicalRevision(threadId)
              .then(({ revision, running }) => {
                if (
                  closed ||
                  (revision === lastRevision && running === lastRunning)
                )
                  return;
                lastRevision = revision;
                lastRunning = running;
                enqueueObservation("running", revision);
                if (running) return;
                const followup = window.setTimeout(() => {
                  followups.delete(followup);
                  if (!closed && lastRevision === revision && !lastRunning) {
                    enqueueObservation("idle", revision);
                  }
                }, 150);
                followups.add(followup);
              })
              .finally(() => {
                readingRevision = false;
              });
          }, 20);
          closeStream = () => {
            if (closed) return;
            closed = true;
            window.clearInterval(interval);
            followups.forEach((followup) => window.clearTimeout(followup));
            followups.clear();
            try {
              controller.close();
            } catch {
              // The reader may already have closed after an abort.
            }
          };
          request.signal.addEventListener("abort", closeStream, {
            once: true,
          });
        },
        cancel() {
          closeStream();
        },
      });
      return new Response(body, {
        headers: {
          "cache-control": "no-cache",
          "content-type": "text/event-stream",
        },
        status: 200,
      });
    };
  }, bindingName);
}

export async function installMockApi(
  page: Page,
  handlers: MockApiHandler[],
  unhandledDetail = (context: MockApiContext) =>
    `Unhandled test route: ${context.method} ${context.path}`,
  apiOrigin = API_ORIGIN,
) {
  await page.route(`${apiOrigin}/api/v1/**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const context: MockApiContext = {
      method: request.method(),
      path: url.pathname,
      request,
      route,
      url,
    };

    if (context.method === "OPTIONS") {
      await fulfillNoContent(route);
      return;
    }

    for (const handler of handlers) {
      if (await handler(context)) {
        return;
      }
    }

    // Existing workspace fixtures have no generated Markdown documents. Tests
    // with artifacts register their own handler above this empty collection.
    if (
      context.method === "GET" &&
      /^\/api\/v1\/projects\/[^/]+\/artifacts$/.test(context.path)
    ) {
      await fulfillJson(route, { items: [], next_cursor: null });
      return;
    }

    const detail = unhandledDetail(context);
    reportBrowserContractViolation(page, detail);
    await route.abort("blockedbyclient");
  });
}

export async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    body: JSON.stringify(body),
    headers: {
      ...corsHeaders,
      "content-type": "application/json",
    },
    status,
  });
}

export async function fulfillNoContent(route: Route) {
  await route.fulfill({
    body: "",
    headers: corsHeaders,
    status: 204,
  });
}

export function errorResponse(
  code: string,
  message: string,
  details: Record<string, unknown> = {},
) {
  return {
    error: {
      code,
      details,
      message,
      request_id: "playwright-mock-request",
    },
  };
}
