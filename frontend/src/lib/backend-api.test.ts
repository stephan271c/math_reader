import test from "node:test";
import assert from "node:assert/strict";

import {
  createDocumentChatAnchor,
  deleteDocumentChatAnchor,
  getDocumentStatementDetail,
  listDocumentChatAnchors,
  listDocumentStatementCatalog,
  resolveDocumentSelection,
  resumeDocumentStatements,
  retryDocumentOcr,
  saveAnnotatedDocumentPdf,
  updateProjectName,
  uploadProjectDocument,
} from "./backend-api";
import { ApiError as StructuredApiError } from "./api-errors";
import {
  captureFetchRequest,
  jsonResponse,
  requestFromInput,
  withMockFetch,
  type RecordedFetchRequest,
} from "./test-fetch";
import { apiRoutes, buildApiPath } from "../../tests/fixtures/api-routes";

test("updateProjectName sends project rename as JSON patch", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "project-1", name: "New Name" });
    },
    async () => {
      const project = await updateProjectName(
        "http://api.test",
        "project-1",
        "New Name",
      );

      assert.equal(project.name, "New Name");
      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.updateProject, {
          project_id: "project-1",
        })}`,
      );
      assert.equal(calls[0].method, "PATCH");
      assert.deepEqual(JSON.parse(calls[0].bodyText), { name: "New Name" });
    },
  );
});

test("uploadProjectDocument sends extraction settings in multipart payload", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        file,
        "Paper",
        {
          apiKey: "frontend-key",
          model: "openrouter/owl-alpha",
          provider: "openrouter",
          baseUrl: "https://openrouter.ai/api/v1",
          chunkLimit: 30000,
          reasoningEffort: "high",
        },
      );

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
      assert.equal(body.get("title"), "Paper");
      assert.equal(body.get("extraction_api_key"), "frontend-key");
      assert.equal(body.get("extraction_model"), "openrouter/owl-alpha");
      assert.equal(body.get("extraction_provider"), "openrouter");
      assert.equal(
        body.get("extraction_base_url"),
        "https://openrouter.ai/api/v1",
      );
      assert.equal(body.get("extraction_chunk_limit"), "30000");
      assert.equal(body.get("extraction_reasoning_effort"), "high");
    },
  );
});

test("uploadProjectDocument sends chunk limit without partial credentials", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        file,
        "Paper",
        {
          apiKey: "frontend-key",
          model: "openrouter/owl-alpha",
          provider: "openrouter",
          baseUrl: "",
          chunkLimit: 30000,
        },
      );

      assert.equal(calls.length, 1);
      const body = calls[0].formData;
      assert.ok(body instanceof FormData);
      assert.equal(body.get("extraction_api_key"), null);
      assert.equal(body.get("extraction_model"), null);
      assert.equal(body.get("extraction_provider"), null);
      assert.equal(body.get("extraction_base_url"), null);
      assert.equal(body.get("extraction_chunk_limit"), "30000");
    },
  );
});

test("uploadProjectDocument sends reasoning effort without partial credentials", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        file,
        "Paper",
        {
          apiKey: "",
          model: "",
          provider: "",
          baseUrl: "",
          reasoningEffort: "none",
        },
      );

      assert.equal(calls.length, 1);
      const body = calls[0].formData;
      assert.ok(body instanceof FormData);
      assert.equal(body.get("extraction_api_key"), null);
      assert.equal(body.get("extraction_model"), null);
      assert.equal(body.get("extraction_provider"), null);
      assert.equal(body.get("extraction_base_url"), null);
      assert.equal(body.get("extraction_reasoning_effort"), "none");
    },
  );
});

test("uploadProjectDocument omits incomplete extraction settings", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        file,
        "Paper",
        {
          apiKey: "frontend-key",
          model: "openrouter/owl-alpha",
          provider: "openrouter",
          baseUrl: "",
        },
      );

      assert.equal(calls.length, 1);
      const body = calls[0].formData;
      assert.ok(body instanceof FormData);
      assert.equal(body.get("extraction_api_key"), null);
      assert.equal(body.get("extraction_model"), null);
      assert.equal(body.get("extraction_provider"), null);
      assert.equal(body.get("extraction_base_url"), null);
      assert.equal(body.get("extraction_chunk_limit"), null);
    },
  );
});

test("uploadProjectDocument omits blank extraction settings", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      const file = new File(["pdf"], "paper.pdf", { type: "application/pdf" });
      await uploadProjectDocument(
        "http://api.test",
        "project-1",
        file,
        "Paper",
        {
          apiKey: "",
          model: "",
          provider: "",
          baseUrl: "",
        },
      );

      assert.equal(calls.length, 1);
      const body = calls[0].formData;
      assert.ok(body instanceof FormData);
      assert.equal(body.get("extraction_api_key"), null);
      assert.equal(body.get("extraction_model"), null);
      assert.equal(body.get("extraction_provider"), null);
      assert.equal(body.get("extraction_base_url"), null);
      assert.equal(body.get("extraction_chunk_limit"), null);
    },
  );
});

test("retryDocumentOcr sends extraction settings as JSON", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api/v1",
        chunkLimit: 30000,
        reasoningEffort: "high",
      });

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
          document_id: "doc-1",
        })}`,
      );
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        api_key: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "openrouter",
        base_url: "https://openrouter.ai/api/v1",
        chunk_limit: 30000,
        reasoning_effort: "high",
      });
    },
  );
});

test("retryDocumentOcr sends chunk limit without partial credentials", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api/v1",
        chunkLimit: 30000,
      });

      assert.equal(calls.length, 1);
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        chunk_limit: 30000,
      });
    },
  );
});

test("retryDocumentOcr sends reasoning effort without partial credentials", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api/v1",
        reasoningEffort: "none",
      });

      assert.equal(calls.length, 1);
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        reasoning_effort: "none",
      });
    },
  );
});

test("retryDocumentOcr omits incomplete extraction settings", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api/v1",
      });

      assert.equal(calls.length, 1);
      assert.equal(calls[0].bodyText, "");
      assert.equal(calls[0].contentType, "");
    },
  );
});

test("retryDocumentOcr defaults omitted provider to openai", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await retryDocumentOcr("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "",
        baseUrl: "https://openrouter.ai/api/v1",
      });

      assert.equal(calls.length, 1);
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        api_key: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "openai",
        base_url: "https://openrouter.ai/api/v1",
      });
    },
  );
});

test("resumeDocumentStatements sends extraction settings as JSON", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        id: "doc-1",
        title: "Doc",
        status: "statements_pending",
      });
    },
    async () => {
      await resumeDocumentStatements("http://api.test", "doc-1", {
        apiKey: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api/v1",
        chunkLimit: 30000,
        reasoningEffort: "high",
      });

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
          document_id: "doc-1",
        })}`,
      );
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        api_key: "frontend-key",
        model: "openrouter/owl-alpha",
        provider: "openrouter",
        base_url: "https://openrouter.ai/api/v1",
        chunk_limit: 30000,
        reasoning_effort: "high",
      });
    },
  );
});

test("resumeDocumentStatements can request force refresh", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        id: "doc-1",
        title: "Doc",
        status: "statements_pending",
      });
    },
    async () => {
      await resumeDocumentStatements("http://api.test", "doc-1", undefined, {
        forceRefresh: true,
      });

      assert.equal(calls.length, 1);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
          document_id: "doc-1",
        })}?force_refresh=true`,
      );
    },
  );
});

test("resolveDocumentSelection posts selection geometry to resolve endpoint", async () => {
  const calls: RecordedFetchRequest[] = [];
  const requestSignals: AbortSignal[] = [];
  const controller = new AbortController();
  await withMockFetch(
    async (input, init) => {
      const request = await requestFromInput(input, init);
      requestSignals.push(request.signal);
      calls.push(await captureFetchRequest(request));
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
    },
    async () => {
      const result = await resolveDocumentSelection(
        "http://api.test",
        "doc-1",
        {
          pages: [
            {
              page_index: 0,
              rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
            },
          ],
          text: "raw text",
        },
        { signal: controller.signal },
      );

      assert.equal(calls.length, 1);
      assert.equal(requestSignals.length, 1);
      assert.equal(requestSignals[0].aborted, false);
      controller.abort();
      assert.equal(requestSignals[0].aborted, true);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.resolveDocumentSelection, {
          document_id: "doc-1",
        })}`,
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
    },
  );
});

test("saveAnnotatedDocumentPdf uploads a PDF multipart payload", async () => {
  const calls: RecordedFetchRequest[] = [];
  const requestSignals: AbortSignal[] = [];
  const controller = new AbortController();
  await withMockFetch(
    async (input, init) => {
      const request = await requestFromInput(input, init);
      requestSignals.push(request.signal);
      calls.push(await captureFetchRequest(request));
      return jsonResponse({
        document_id: "doc-1",
        annotation_revision: 1,
        annotated_pdf_sha256: "a".repeat(64),
        has_annotated_pdf: true,
      });
    },
    async () => {
      const file = new File(["%PDF-1.4 annotated"], "paper.pdf", {
        type: "application/pdf",
      });
      const metadata = await saveAnnotatedDocumentPdf(
        "http://api.test",
        "doc-1",
        file,
        { signal: controller.signal },
      );

      assert.equal(calls.length, 1);
      assert.equal(requestSignals.length, 1);
      assert.equal(requestSignals[0].aborted, false);
      controller.abort();
      assert.equal(requestSignals[0].aborted, true);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.saveAnnotatedDocumentPdf, {
          document_id: "doc-1",
        })}`,
      );
      assert.equal(calls[0].method, "PUT");
      assert.ok(calls[0].formData instanceof FormData);
      assert.equal((calls[0].formData.get("file") as File).name, "paper.pdf");
      assert.equal(metadata.annotation_revision, 1);
    },
  );
});

test("document chat anchor helpers create and list anchors", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      if ((await requestFromInput(input)).method === "GET") {
        return jsonResponse([]);
      }
      return jsonResponse({
        id: "anchor-1",
        document_id: "doc-1",
        thread_id: "thread-1",
        message_id: "message-1",
        selected_text: "selected text",
        pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
        source_offsets: { start: 1, end: 4 },
        sentence_indices: [0],
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
      });
    },
    async () => {
      await createDocumentChatAnchor("http://api.test", "doc-1", {
        thread_id: "thread-1",
        message_id: "message-1",
        selected_text: "selected text",
        pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
        source_offsets: { start: 1, end: 4 },
        sentence_indices: [0],
      });
      await listDocumentChatAnchors("http://api.test", "doc-1");

      assert.equal(calls[0].method, "POST");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.createDocumentChatAnchor, {
          document_id: "doc-1",
        })}`,
      );
      assert.deepEqual(JSON.parse(calls[0].bodyText), {
        thread_id: "thread-1",
        message_id: "message-1",
        selected_text: "selected text",
        pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
        source_offsets: { start: 1, end: 4 },
        sentence_indices: [0],
      });
      assert.equal(calls[1].method, "GET");
      assert.equal(
        calls[1].url,
        `http://api.test${buildApiPath(apiRoutes.listDocumentChatAnchors, {
          document_id: "doc-1",
        })}`,
      );
    },
  );
});

test("listDocumentStatementCatalog loads the document statement catalog", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse([
        {
          document_id: "doc-1",
          document_title: "Alpha Notes",
          statement_index: 4,
          name: "Theorem 4.5",
          statement_type: "Theorem",
          author_label: "4.5",
          system_number: "T4.5",
          aliases: ["Theorem 4.5", "4.5", "T4.5"],
        },
      ]);
    },
    async () => {
      const result = await listDocumentStatementCatalog(
        "http://api.test",
        "doc-1",
      );

      assert.equal(calls.length, 1);
      assert.equal(calls[0].method, "GET");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.listDocumentStatementCatalog, {
          document_id: "doc-1",
        })}`,
      );
      assert.equal(result[0].name, "Theorem 4.5");
    },
  );
});

test("getDocumentStatementDetail loads rich statement metadata", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        document_id: "doc-1",
        document_title: "Alpha Notes",
        statement_index: 4,
        name: "Theorem 4.5",
        statement_type: "Theorem",
        author_label: "4.5",
        system_number: "T4.5",
        aliases: ["Theorem 4.5", "4.5", "T4.5"],
        statement_text: "Theorem 4.5. A useful result.",
        proof_text: "Proof.",
        references: ["Lemma 4.4"],
        used_by: [],
        page_indices: [2],
        pdf_regions: [],
        line_regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
        markdown_start_line: 12,
        markdown_end_line: 14,
        proof_page_indices: [],
        proof_pdf_regions: [],
        proof_line_regions: [],
        proof_markdown_start_line: null,
        proof_markdown_end_line: null,
      });
    },
    async () => {
      const result = await getDocumentStatementDetail(
        "http://api.test",
        "doc-1",
        4,
      );

      assert.equal(calls.length, 1);
      assert.equal(calls[0].method, "GET");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.getDocumentStatementDetail, {
          document_id: "doc-1",
          statement_index: 4,
        })}`,
      );
      assert.equal(result.statement_text, "Theorem 4.5. A useful result.");
    },
  );
});

test("deleteDocumentChatAnchor sends document-scoped delete request", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return new Response(null, { status: 204 });
    },
    async () => {
      await deleteDocumentChatAnchor("http://api.test", "doc-1", "anchor-1");

      assert.equal(calls.length, 1);
      assert.equal(calls[0].method, "DELETE");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.deleteDocumentChatAnchor, {
          anchor_id: "anchor-1",
          document_id: "doc-1",
        })}`,
      );
    },
  );
});

test("backend api wrappers expose structured error responses", async () => {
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
        updateProjectName("http://api.test", "project-1", "Duplicate"),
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
          return true;
        },
      );
    },
  );
});
