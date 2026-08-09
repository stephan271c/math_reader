import assert from "node:assert/strict";
import test from "node:test";
import { NextRequest } from "next/server";

import { DEFAULT_API_URL } from "@/lib/chat/config";
import { withMockFetch } from "@/test/fetch";

import { GET } from "./documents/[documentId]/pdf/route";

const VALID_UUID = "123e4567-e89b-12d3-a456-426614174000";

function request(search = ""): NextRequest {
  return new NextRequest(
    `http://frontend.test/api/documents/${VALID_UUID}/pdf${search}`,
  );
}

function context(documentId = VALID_UUID): {
  params: Promise<{ documentId: string }>;
} {
  return {
    params: Promise.resolve({ documentId }),
  };
}

function expectedDocumentPdfUrl(documentId: string): string {
  return `${DEFAULT_API_URL}/api/v1/documents/${documentId}/pdf`;
}

function forbidSuccessBuffering(response: Response): Response {
  Object.defineProperties(response, {
    arrayBuffer: {
      value: async () => {
        throw new Error("successful PDF responses must not be buffered");
      },
    },
    text: {
      value: async () => {
        throw new Error("successful PDF responses must not be read as text");
      },
    },
  });
  return response;
}

test("GET ignores caller-controlled apiUrl when proxying PDF requests", async () => {
  const calls: Array<{ cache: RequestCache | undefined; url: string }> = [];

  await withMockFetch(
    async (input, init) => {
      const upstreamRequest =
        input instanceof Request ? input : new Request(input, init);
      calls.push({ cache: init?.cache, url: upstreamRequest.url });
      return new Response("pdf", {
        headers: { "content-type": "application/pdf" },
      });
    },
    async () => {
      const response = await GET(
        request("?apiUrl=http://169.254.169.254/latest/meta-data"),
        context(),
      );

      assert.equal(response.status, 200);
      assert.equal(calls.length, 1);
      assert.equal(calls[0].cache, "no-store");
      assert.equal(calls[0].url, expectedDocumentPdfUrl(VALID_UUID));
    },
  );
});

test("GET rejects non-UUID document IDs before fetching upstream", async () => {
  let fetchCalled = false;

  await withMockFetch(
    async () => {
      fetchCalled = true;
      return new Response("unreachable");
    },
    async () => {
      const response = await GET(request(), context("../metadata"));

      assert.equal(response.status, 400);
      assert.equal(response.headers.get("content-type"), "text/plain");
      assert.equal(await response.text(), "Invalid document ID.");
      assert.equal(fetchCalled, false);
    },
  );
});

test("GET accepts UUID-format document IDs without requiring v4 casing", async () => {
  const nonV4UppercaseUuid = "123E4567-E89B-12D3-A456-426614174000";
  const calls: string[] = [];

  await withMockFetch(
    async (input, init) => {
      const upstreamRequest =
        input instanceof Request ? input : new Request(input, init);
      calls.push(upstreamRequest.url);
      return new Response("pdf", {
        headers: { "content-type": "application/pdf" },
      });
    },
    async () => {
      const response = await GET(request(), context(nonV4UppercaseUuid));

      assert.equal(response.status, 200);
      assert.deepEqual(calls, [expectedDocumentPdfUrl(nonV4UppercaseUuid)]);
    },
  );
});

test("GET streams successful PDF responses with selected headers", async () => {
  const upstreamBody = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode("%PDF streamed"));
      controller.close();
    },
  });
  const upstreamResponse = forbidSuccessBuffering(
    new Response(upstreamBody, {
      headers: {
        "content-disposition": 'inline; filename="paper.pdf"',
        "content-type": "application/pdf",
      },
      status: 206,
    }),
  );

  await withMockFetch(
    async () => upstreamResponse,
    async () => {
      const response = await GET(request(), context());

      assert.equal(response.status, 206);
      assert.equal(response.headers.get("cache-control"), "no-store");
      assert.equal(
        response.headers.get("content-disposition"),
        'inline; filename="paper.pdf"',
      );
      assert.equal(response.headers.get("content-type"), "application/pdf");
      assert.equal(await response.text(), "%PDF streamed");
    },
  );
});

test("GET does not buffer successful responses when upstream body is null", async () => {
  const upstreamResponse = forbidSuccessBuffering(
    new Response(null, {
      headers: {
        "content-disposition": "attachment",
        "content-type": "application/pdf",
      },
    }),
  );

  await withMockFetch(
    async () => upstreamResponse,
    async () => {
      const response = await GET(request(), context());

      assert.equal(response.status, 200);
      assert.equal(response.body, null);
      assert.equal(response.headers.get("cache-control"), "no-store");
      assert.equal(response.headers.get("content-disposition"), "attachment");
      assert.equal(response.headers.get("content-type"), "application/pdf");
      assert.equal(await response.text(), "");
    },
  );
});

test("GET preserves non-OK upstream status, content type, and text body", async () => {
  await withMockFetch(
    async () =>
      new Response(JSON.stringify({ detail: "missing" }), {
        headers: { "content-type": "application/json" },
        status: 404,
      }),
    async () => {
      const response = await GET(request(), context());

      assert.equal(response.status, 404);
      assert.equal(response.headers.get("content-type"), "application/json");
      assert.equal(await response.text(), '{"detail":"missing"}');
    },
  );
});

test("GET returns a proxy error response when upstream fetch rejects", async () => {
  await withMockFetch(
    async () => {
      throw new TypeError("network unavailable");
    },
    async () => {
      const response = await GET(request(), context());

      assert.equal(response.status, 502);
      assert.equal(response.headers.get("content-type"), "text/plain");
      assert.equal(await response.text(), "Failed to fetch document PDF.");
    },
  );
});

test("GET propagates caller cancellation to the upstream PDF request", async () => {
  const controller = new AbortController();
  const proxyRequest = new NextRequest(
    `http://frontend.test/api/documents/${VALID_UUID}/pdf`,
    { signal: controller.signal },
  );
  let upstreamSignal: AbortSignal | null | undefined;

  await withMockFetch(
    async (_input, init) => {
      upstreamSignal = init?.signal;
      return await new Promise<Response>((_resolve, reject) => {
        upstreamSignal?.addEventListener(
          "abort",
          () => reject(upstreamSignal?.reason),
          { once: true },
        );
      });
    },
    async () => {
      const responsePromise = GET(proxyRequest, context());
      await Promise.resolve();

      assert.equal(upstreamSignal, proxyRequest.signal);
      controller.abort(new DOMException("Client disconnected", "AbortError"));

      const response = await responsePromise;
      assert.equal(upstreamSignal?.aborted, true);
      assert.equal(response.status, 502);
    },
  );
});
