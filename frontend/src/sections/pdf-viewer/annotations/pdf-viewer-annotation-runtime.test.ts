import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import {
  AnnotationResponseContractError,
  annotationRevisionFromResponse,
  reportAnnotationAutosaveFailure,
  saveAnnotations,
  validateAnnotationNotModifiedResponse,
} from "./pdf-viewer-annotation-runtime";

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

test("annotation save sends bounded JSON state and never PDF or multipart content", async (t) => {
  const originalFetch = globalThis.fetch;
  let request: Request | undefined;
  globalThis.fetch = async (input, init) => {
    request = new Request(input, init);
    return new Response(null, { headers: { ETag: '"1"' }, status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  await saveAnnotations({
    apiUrl: "http://api.test",
    backendDocumentId: "document-1",
    expectedRevision: 0,
    signal: new AbortController().signal,
    snapshot: { annotations: [], deleted_annotation_ids: [], version: 1 },
  });

  assert.ok(request);
  assert.equal(request.method, "PUT");
  assert.equal(request.headers.get("content-type"), "application/json");
  assert.equal(
    request.headers.get("content-type")?.includes("multipart"),
    false,
  );
  assert.equal((await request.text()).includes("application/pdf"), false);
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
