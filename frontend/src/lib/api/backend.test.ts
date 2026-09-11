import test from "node:test";
import assert from "node:assert/strict";

import {
  getDocumentPdfBuffer,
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
  requestFromInput,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";

test("getDocumentPdfBuffer requests FastAPI directly", async () => {
  const calls: RecordedFetchRequest[] = [];
  const pdf = new Uint8Array([0x25, 0x50, 0x44, 0x46]);

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(pdf, {
        headers: { "content-type": "application/pdf" },
      });
    },
    async () => {
      const result = await getDocumentPdfBuffer(
        "document-1",
        "http://api.test",
      );

      assert.deepEqual(new Uint8Array(result), pdf);
      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.getDocumentPdf, {
          document_id: "document-1",
        })}`,
      );
      assert.equal(calls[0].method, "GET");
    },
  );
});

test("getDocumentPdfBuffer forwards cancellation to the direct request", async () => {
  const controller = new AbortController();
  let observedSignal: AbortSignal | undefined;

  await withMockFetch(
    async (input, init) => {
      const request = await requestFromInput(input, init);
      observedSignal = request.signal;
      if (request.signal.aborted) {
        throw request.signal.reason;
      }
      return new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener(
          "abort",
          () => reject(request.signal.reason),
          { once: true },
        );
      });
    },
    async () => {
      const request = getDocumentPdfBuffer("document-1", "http://api.test", {
        signal: controller.signal,
      });
      controller.abort(new DOMException("cancelled", "AbortError"));

      await assert.rejects(
        request,
        (error: Error) => error.name === "AbortError",
      );
      assert.equal(observedSignal?.aborted, true);
    },
  );
});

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
      return jsonResponse({
        id: "doc-1",
        processing_status: {
          completed: 0,
          failure: null,
          phase: "ocr",
          total: null,
        },
        title: "Doc",
      });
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
        processing_status: {
          completed: 0,
          failure: null,
          phase: "ocr",
          total: null,
        },
        title: "Paper",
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
        arxiv_identifier: "https://arxiv.org/pdf/2012.40013",
      });
    },
  );
});

test("upload and arXiv import retain actionable filename-conflict errors", async () => {
  const message =
    "A document with this filename already exists in this project.";
  await withMockFetch(
    async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "document_filename_conflict",
            message,
            request_id: "req_filename_conflict",
          },
        }),
        { status: 409, headers: { "content-type": "application/json" } },
      ),
    async () => {
      const admissions = [
        () =>
          uploadProjectDocument(
            "http://api.test",
            "project-1",
            new File(["pdf"], "paper.pdf", { type: "application/pdf" }),
          ),
        () =>
          importArxivProjectDocument(
            "http://api.test",
            "project-1",
            "2012.40013",
          ),
      ];
      for (const admit of admissions) {
        await assert.rejects(admit, (error) => {
          assert.ok(error instanceof StructuredApiError);
          assert.equal(error.message, message);
          assert.equal(error.code, "document_filename_conflict");
          assert.equal(error.status, 409);
          return true;
        });
      }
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

test("concurrency override reaches upload, import, retry, and resume requests", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1" });
    },
    async () => {
      const settings = { concurrency: 4 };
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        new File(["pdf"], "paper.pdf", { type: "application/pdf" }),
        settings,
      );
      await importArxivProjectDocument(
        "http://api.test",
        "project-1",
        "2012.40013",
        settings,
      );
      await retryDocumentOcr("http://api.test", "doc-1", settings);
      await resumeDocumentStatements("http://api.test", "doc-1", settings);
      assert.deepEqual(Array.from(calls[0].formData!.keys()), [
        "file",
        "extraction_concurrency",
      ]);
      assert.equal(calls[0].formData!.get("extraction_concurrency"), "4");
      assert.deepEqual(calls[1].jsonBody, {
        arxiv_identifier: "2012.40013",
        extraction_config: { concurrency: 4 },
      });
      assert.deepEqual(calls[2].jsonBody, { concurrency: 4 });
      assert.deepEqual(calls[3].jsonBody, { concurrency: 4 });
    },
  );
});

test("retryDocumentOcr applies the browser-owned chunk limit as JSON", async () => {
  const cases: Array<{
    name: string;
    settings: ExtractionPipelineSettings;
    expectedBody?: Record<string, unknown>;
  }> = [
    {
      name: "chunk limit",
      settings: {
        chunkLimit: 14000,
      },
      expectedBody: { chunk_limit: 14000 },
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
