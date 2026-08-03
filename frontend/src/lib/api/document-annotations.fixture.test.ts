import assert from "node:assert/strict";
import test from "node:test";

import type { SaveDocumentAnnotationsRequest } from "@/lib/api-client/types.gen";
import type { MockApiContext } from "../../../tests/fixtures/api-core";
import { documentAnnotationHandlers } from "../../../tests/fixtures/document-annotations";

type FulfillOptions = Parameters<MockApiContext["route"]["fulfill"]>[0];

function mockContext({
  body,
  documentId = "doc-1",
  headers = {},
  method,
}: {
  body?: SaveDocumentAnnotationsRequest;
  documentId?: string;
  headers?: Record<string, string>;
  method: "GET" | "PUT";
}): { context: MockApiContext; responses: FulfillOptions[] } {
  const path = `/api/v1/documents/${documentId}/annotations`;
  const responses: FulfillOptions[] = [];
  return {
    context: {
      method,
      path,
      request: {
        headers: () => headers,
        postDataJSON: () => body,
      } as MockApiContext["request"],
      route: {
        fulfill: async (response: FulfillOptions) => {
          responses.push(response);
        },
      } as MockApiContext["route"],
      url: new URL(`http://localhost:8000${path}`),
    },
    responses,
  };
}

test("shared annotation fixture serves and revisions structured snapshots", async () => {
  const [handler] = documentAnnotationHandlers(
    (documentId) => documentId === "doc-1",
  );
  assert.ok(handler);

  const initialRead = mockContext({ method: "GET" });
  assert.equal(await handler(initialRead.context), true);
  assert.deepEqual(initialRead.responses, [
    {
      body: JSON.stringify({
        revision: 0,
        snapshot: {
          annotations: [],
          deleted_annotation_ids: [],
          version: 1,
        },
      }),
      headers: {
        "access-control-allow-headers": "content-type, if-none-match",
        "access-control-allow-methods": "GET,POST,PUT,PATCH,DELETE,OPTIONS",
        "access-control-allow-origin": "*",
        "access-control-expose-headers":
          "etag, x-chat-canonical-revision, x-resumable-stream-id",
        "content-type": "application/json",
        ETag: '"0"',
      },
      status: 200,
    },
  ]);

  const snapshot = {
    annotations: [],
    deleted_annotation_ids: ["source-annotation"],
    version: 1 as const,
  };
  const save = mockContext({
    body: { expected_revision: 0, snapshot },
    method: "PUT",
  });
  assert.equal(await handler(save.context), true);
  assert.equal(save.responses[0]?.status, 204);
  assert.equal(save.responses[0]?.headers?.ETag, '"1"');

  const notModified = mockContext({
    headers: { "if-none-match": '"1"' },
    method: "GET",
  });
  assert.equal(await handler(notModified.context), true);
  assert.equal(notModified.responses[0]?.status, 304);
  assert.equal(notModified.responses[0]?.headers?.ETag, '"1"');

  const staleSave = mockContext({
    body: { expected_revision: 0, snapshot },
    method: "PUT",
  });
  assert.equal(await handler(staleSave.context), true);
  assert.equal(staleSave.responses[0]?.status, 409);
  assert.match(
    staleSave.responses[0]?.body?.toString() ?? "",
    /"current_revision":1/,
  );
});
