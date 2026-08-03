import test from "node:test";
import assert from "node:assert/strict";

import {
  importArxivProjectDocument,
  resumeDocumentStatements,
  retryDocumentOcr,
  uploadProjectDocument,
  type ExtractionPipelineSettings,
} from "@/lib/api/backend";
import { updateProject } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { ApiError as StructuredApiError } from "@/lib/api/errors";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";

test("ordinary generated operations return their response body", async () => {
  await withMockFetch(
    async () => jsonResponse({ id: "project-1", name: "New Name" }),
    async () => {
      const project = await updateProject({
        body: { name: "New Name" },
        client: backendClient("http://api.test"),
        path: { project_id: "project-1" },
      });

      assert.deepEqual(project, { id: "project-1", name: "New Name" });
    },
  );
});

test("uploadProjectDocument sends file-only multipart for untouched settings", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument("http://api.test", "project-1", file);

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.uploadProjectDocument, {
          project_id: "project-1",
        })}`,
      );
      assert.equal(calls[0].method, "POST");
      const body = calls[0].formData;
      assert.ok(body instanceof FormData);
      assert.deepEqual(Array.from(body.keys()), ["file"]);
      assert.equal((body.get("file") as File).name, "paper.pdf");
    },
  );
});

test("importArxivProjectDocument omits extraction config when untouched", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        id: "doc-arxiv",
        title: "Paper",
        status: "ocr_pending",
      });
    },
    async () => {
      await importArxivProjectDocument(
        "http://api.test",
        "project-1",
        "https://arxiv.org/pdf/2012.40013",
      );

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.importArxivProjectDocument, {
          project_id: "project-1",
        })}`,
      );
      assert.equal(calls[0].method, "POST");
      assert.equal(calls[0].contentType, "application/json");
      assert.equal(calls[0].formData, null);
      assert.deepEqual(calls[0].jsonBody, {
        arxiv_reference: "https://arxiv.org/pdf/2012.40013",
      });
    },
  );
});

test("changing one setting sends exactly that extraction override", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return new Response(null, { status: 202 });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        chunkLimit: 12000,
      });

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
          document_id: "doc-1",
        })}`,
      );
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        chunk_limit: 12000,
      });
    },
  );
});

test("retryDocumentOcr applies partial extraction settings as JSON", async () => {
  const cases: Array<{
    name: string;
    settings: ExtractionPipelineSettings;
    expectedBody?: Record<string, unknown>;
  }> = [
    {
      name: "chunk limit independent from credentials",
      settings: {
        chunkLimit: 14000,
      },
      expectedBody: { chunk_limit: 14000 },
    },
    {
      name: "reasoning effort without partial credentials",
      settings: {
        reasoningEffort: "none",
      },
      expectedBody: { reasoning_effort: "none" },
    },
    {
      name: "omits incomplete extraction settings",
      settings: {
        apiKey: " ",
        model: "",
        provider: "",
        baseUrl: " ",
      },
    },
  ];

  for (const { name, settings, expectedBody } of cases) {
    const calls: RecordedFetchRequest[] = [];
    await withMockFetch(
      async (input) => {
        calls.push(await captureFetchRequest(input));
        return new Response(null, { status: 202 });
      },
      async () => {
        await retryDocumentOcr("http://api.test", "doc-1", settings);

        assert.equal(calls.length, 1, name);
        if (expectedBody) {
          assert.deepEqual(JSON.parse(calls[0].bodyText), expectedBody, name);
        } else {
          assert.equal(calls[0].bodyText, "", name);
          assert.equal(calls[0].contentType, "", name);
        }
      },
    );
  }
});

test("retryDocumentOcr never infers a provider or credential peers", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return new Response(null, { status: 202 });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
      });

      assert.equal(calls.length, 1);
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        api_key: "frontend-key",
      });
    },
  );
});

test("resumeDocumentStatements uses the one resume endpoint", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return new Response(null, { status: 202 });
    },
    async () => {
      await resumeDocumentStatements("http://api.test", "doc-1");

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
          document_id: "doc-1",
        })}`,
      );
      assert.equal(calls[0].bodyText, "");
      assert.equal(calls[0].contentType, "");
    },
  );
});

test("configured generated client exposes structured error responses", async () => {
  await withMockFetch(
    async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "project_name_conflict",
            message: "A project with this name already exists.",
            details: { field: "name" },
            request_id: "req_project_conflict",
          },
        }),
        {
          status: 409,
          headers: { "content-type": "application/json" },
        },
      ),
    async () => {
      await assert.rejects(
        updateProject({
          body: { name: "Duplicate" },
          client: backendClient("http://api.test"),
          path: { project_id: "project-1" },
        }),
        (error) => {
          assert.equal(error instanceof StructuredApiError, true);
          assert.equal(
            (error as StructuredApiError).message,
            "A project with this name already exists.",
          );
          assert.equal(
            (error as StructuredApiError).code,
            "project_name_conflict",
          );
          assert.deepEqual((error as StructuredApiError).details, {
            field: "name",
          });
          assert.equal(
            (error as StructuredApiError).requestId,
            "req_project_conflict",
          );
          assert.equal((error as StructuredApiError).status, 409);
          return true;
        },
      );
    },
  );
});

test("configured generated client preserves abort errors", async () => {
  await withMockFetch(
    async () => {
      throw new DOMException("cancelled", "AbortError");
    },
    async () => {
      await assert.rejects(
        updateProject({
          body: { name: "New Name" },
          client: backendClient("http://api.test"),
          path: { project_id: "project-1" },
        }),
        (error: Error) => error.name === "AbortError",
      );
    },
  );
});
