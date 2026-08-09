import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import {
  AnnotationResponseContractError,
  annotationRevisionFromResponse,
  readAnnotations,
  reportAnnotationAutosaveFailure,
  saveAnnotations,
  validateAnnotationNotModifiedResponse,
} from "./pdf-viewer-annotation-runtime";
import { AnnotationRevisionConflictError } from "./annotation-autosave-coordinator";

const emptySnapshot = {
  annotations: [],
  deleted_annotation_ids: [],
  version: 1 as const,
};

test("annotation responses require an exact strong nonnegative revision ETag", () => {
  assert.deepEqual(
    annotationRevisionFromResponse(
      new Response(null, { headers: { ETag: '"12"' } }),
    ),
    { etag: '"12"', revision: 12 },
  );
  for (const etag of [undefined, "12", 'W/"12"', '"-1"', '"1.5"', '"01"']) {
    const response = new Response(null, {
      headers: etag ? { ETag: etag } : undefined,
    });
    assert.throws(
      () => annotationRevisionFromResponse(response),
      AnnotationResponseContractError,
    );
  }
});

test("autosave failures distinguish load, conflict reload, and ordinary save UX", (t) => {
  t.mock.method(console, "error", () => undefined);
  const before = toast.getToasts().length;
  reportAnnotationAutosaveFailure({
    error: new Error("load failed"),
    type: "hydration-failed",
    viewerDocumentId: "viewer",
  });
  reportAnnotationAutosaveFailure({
    error: new Error("conflict"),
    type: "revision-conflict",
    viewerDocumentId: "viewer",
  });
  reportAnnotationAutosaveFailure({
    error: new Error("save failed"),
    type: "save-failed",
    viewerDocumentId: "viewer",
  });
  assert.deepEqual(
    toast
      .getToasts()
      .slice(before)
      .map((entry) => ("title" in entry ? entry.title : undefined)),
    [
      "Annotation load failed",
      "Annotations changed elsewhere",
      "Annotation save failed",
    ],
  );
});

test("annotation read sends an exact conditional request and accepts matching 304", async (t) => {
  const originalFetch = globalThis.fetch;
  const controller = new AbortController();
  let requestUrl = "";
  let requestInit: RequestInit | undefined;
  globalThis.fetch = async (input, init) => {
    requestUrl = String(input);
    requestInit = init;
    return new Response(null, { headers: { ETag: '"3"' }, status: 304 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const result = await readAnnotations({
    apiUrl: "http://api.test/",
    backendDocumentId: "document/1",
    etag: '"3"',
    signal: controller.signal,
  });

  assert.equal(
    requestUrl,
    "http://api.test/api/v1/documents/document%2F1/annotations",
  );
  assert.equal(requestInit?.method, "GET");
  assert.deepEqual(requestInit?.headers, { "If-None-Match": '"3"' });
  assert.equal(requestInit?.signal, controller.signal);
  assert.deepEqual(result, { etag: '"3"', status: "not-modified" });
});

test("annotation read validates snapshots and matching body/ETag revisions", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestInits: RequestInit[] = [];
  const responses = [
    new Response(JSON.stringify({ revision: 2, snapshot: emptySnapshot }), {
      headers: { "content-type": "application/json", ETag: '"2"' },
    }),
    new Response(JSON.stringify({ revision: 2, snapshot: emptySnapshot }), {
      headers: { "content-type": "application/json", ETag: '"3"' },
    }),
    new Response(
      JSON.stringify({
        revision: 2,
        snapshot: { ...emptySnapshot, version: 2 },
      }),
      { headers: { "content-type": "application/json", ETag: '"2"' } },
    ),
    new Response("backend unavailable", { status: 503 }),
  ];
  globalThis.fetch = async (_input, init) => {
    requestInits.push(init ?? {});
    return responses.shift()!;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const input = {
    apiUrl: "http://api.test",
    backendDocumentId: "document-1",
    signal: new AbortController().signal,
  };

  assert.deepEqual(await readAnnotations(input), {
    etag: '"2"',
    status: "ok",
    value: { revision: 2, snapshot: emptySnapshot },
  });
  assert.equal(requestInits[0]?.headers, undefined);
  await assert.rejects(() => readAnnotations(input), {
    name: "AnnotationResponseContractError",
    message: "Annotation response body and ETag revisions disagree.",
  });
  await assert.rejects(
    () => readAnnotations(input),
    /unsupported shape or version/,
  );
  await assert.rejects(
    () => readAnnotations(input),
    /Annotation request failed \(503\)/,
  );
});

test("annotation save sends exact JSON state and returns the response revision", async (t) => {
  const originalFetch = globalThis.fetch;
  const controller = new AbortController();
  let requestUrl = "";
  let requestInit: RequestInit | undefined;
  globalThis.fetch = async (input, init) => {
    requestUrl = String(input);
    requestInit = init;
    return new Response(null, { headers: { ETag: '"7"' }, status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const result = await saveAnnotations({
    apiUrl: "http://api.test/",
    backendDocumentId: "document/1",
    expectedRevision: 6,
    signal: controller.signal,
    snapshot: emptySnapshot,
  });

  assert.equal(
    requestUrl,
    "http://api.test/api/v1/documents/document%2F1/annotations",
  );
  assert.equal(requestInit?.method, "PUT");
  assert.deepEqual(requestInit?.headers, {
    "Content-Type": "application/json",
  });
  assert.equal(requestInit?.signal, controller.signal);
  assert.deepEqual(JSON.parse(String(requestInit?.body)), {
    expected_revision: 6,
    snapshot: emptySnapshot,
  });
  assert.deepEqual(result, { etag: '"7"', revision: 7 });
});

test("annotation save translates a structured revision conflict", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json(
      {
        error: {
          code: "document_annotation_revision_conflict",
          details: { current_revision: 9 },
        },
      },
      { status: 409 },
    );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  await assert.rejects(
    () =>
      saveAnnotations({
        apiUrl: "http://api.test",
        backendDocumentId: "document-1",
        expectedRevision: 8,
        signal: new AbortController().signal,
        snapshot: emptySnapshot,
      }),
    (error) => {
      assert.ok(error instanceof AnnotationRevisionConflictError);
      assert.equal(error.code, "document_annotation_revision_conflict");
      assert.equal(error.currentRevision, 9);
      assert.equal(error.expectedRevision, 8);
      return true;
    },
  );
});

test("not-modified responses require the exact requested strong ETag", () => {
  assert.equal(
    validateAnnotationNotModifiedResponse(
      new Response(null, { headers: { ETag: '"3"' }, status: 304 }),
      '"3"',
    ),
    '"3"',
  );
  assert.throws(
    () =>
      validateAnnotationNotModifiedResponse(
        new Response(null, { status: 304 }),
        '"3"',
      ),
    AnnotationResponseContractError,
  );
  assert.throws(
    () =>
      validateAnnotationNotModifiedResponse(
        new Response(null, { headers: { ETag: '"4"' }, status: 304 }),
        '"3"',
      ),
    AnnotationResponseContractError,
  );
});
