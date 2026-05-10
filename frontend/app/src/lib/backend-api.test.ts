import test from "node:test";
import assert from "node:assert/strict";

import {
  resolveDocumentSelection,
  retryDocumentOcr,
  uploadProjectDocument,
} from "./backend-api";

type FetchCall = {
  bodyText: string;
  contentType: string;
  formData: FormData | null;
  method: string;
  url: string;
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

async function requestFrom(input: RequestInfo | URL): Promise<Request> {
  return input instanceof Request ? input : new Request(input);
}

async function captureCall(input: RequestInfo | URL): Promise<FetchCall> {
  const request = await requestFrom(input);
  const clone = request.clone();
  const contentType = clone.headers.get("content-type") ?? "";
  return {
    bodyText: contentType.includes("multipart/form-data")
      ? ""
      : await clone.text(),
    contentType,
    formData: contentType.includes("multipart/form-data")
      ? await clone.formData()
      : null,
    method: request.method,
    url: request.url,
  };
}

test("uploadProjectDocument sends extraction settings in multipart payload", async () => {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    calls.push(await captureCall(input));
    return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
  };

  try {
    const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
    await uploadProjectDocument("http://api.test", "project-1", file, "Paper", {
      apiKey: "frontend-key",
      model: "openrouter/owl-alpha",
      baseUrl: "https://openrouter.ai/api/v1",
    });

    assert.equal(calls.length, 1);
    assert.equal(
      calls[0].url,
      "http://api.test/api/v1/projects/project-1/documents/upload",
    );
    assert.equal(calls[0].method, "POST");
    const body = calls[0].formData;
    assert.ok(body instanceof FormData);
    assert.equal(body.get("extraction_api_key"), "frontend-key");
    assert.equal(body.get("extraction_model"), "openrouter/owl-alpha");
    assert.equal(body.get("extraction_base_url"), "https://openrouter.ai/api/v1");
    assert.equal(body.get("extraction_chunk_limit"), "10000");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("uploadProjectDocument omits incomplete extraction settings", async () => {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    calls.push(await captureCall(input));
    return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
  };

  try {
    const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
    await uploadProjectDocument("http://api.test", "project-1", file, "Paper", {
      apiKey: "frontend-key",
      model: "openrouter/owl-alpha",
      baseUrl: "",
    });

    assert.equal(calls.length, 1);
    const body = calls[0].formData;
    assert.ok(body instanceof FormData);
    assert.equal(body.get("extraction_api_key"), null);
    assert.equal(body.get("extraction_model"), null);
    assert.equal(body.get("extraction_base_url"), null);
    assert.equal(body.get("extraction_chunk_limit"), null);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("retryDocumentOcr sends extraction settings as JSON", async () => {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    calls.push(await captureCall(input));
    return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
  };

  try {
    await retryDocumentOcr("http://api.test", "doc-1", {
      apiKey: "frontend-key",
      model: "openrouter/owl-alpha",
      baseUrl: "https://openrouter.ai/api/v1",
    });

    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, "http://api.test/api/v1/documents/doc-1/ocr/retry");
    assert.deepEqual(JSON.parse(calls[0].bodyText), {
      api_key: "frontend-key",
      model: "openrouter/owl-alpha",
      base_url: "https://openrouter.ai/api/v1",
      chunk_limit: 10000,
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("retryDocumentOcr omits incomplete extraction settings", async () => {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    calls.push(await captureCall(input));
    return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
  };

  try {
    await retryDocumentOcr("http://api.test", "doc-1", {
      apiKey: "frontend-key",
      model: "",
      baseUrl: "https://openrouter.ai/api/v1",
    });

    assert.equal(calls.length, 1);
    assert.equal(calls[0].bodyText, "");
    assert.equal(calls[0].contentType, "");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("resolveDocumentSelection posts selection geometry to resolve endpoint", async () => {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    calls.push(await captureCall(input));
    return jsonResponse({
      document_id: "doc-1",
      text: "resolved markdown",
      raw_pdf_text: "raw text",
      sentence_indices: [2],
      source_offsets: { start: 10, end: 20 },
      matched_page_indices: [0],
      line_regions: [],
      matched_blocks_by_page: [],
      text_match_score: 0.9,
      resolution_method: "selection_alignment",
    });
  };

  try {
    const result = await resolveDocumentSelection("http://api.test", "doc-1", {
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
        },
      ],
      text: "raw text",
    });

    assert.equal(calls.length, 1);
    assert.equal(
      calls[0].url,
      "http://api.test/api/v1/documents/doc-1/selection/resolve",
    );
    assert.equal(calls[0].method, "POST");
    assert.deepEqual(JSON.parse(calls[0].bodyText), {
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
        },
      ],
      text: "raw text",
    });
    assert.equal(result.text, "resolved markdown");
  } finally {
    globalThis.fetch = originalFetch;
  }
});
