import test from "node:test";
import assert from "node:assert/strict";

import {
  createProjectChatThreadForApi,
  deleteProjectChatThreadForApi,
  editChatMessage,
  getChatThreadForApi,
  listChatThreadMessagesForApi,
  listProjectChatThreadsForApi,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  updateChatThreadTitleForApi,
  updateChatThreadWorkspaceStateForApi,
  type ChatUiMessageStream,
} from "./chat-api";
import { ApiError } from "./api-errors";
import {
  captureFetchRequest,
  withMockFetch,
  type RecordedFetchRequest,
} from "./test-fetch";
import { apiRoutes, buildApiPath } from "../../tests/fixtures/api-routes";

const context = {
  project_id: "project-1",
  selection: null,
  currentPdfName: "Active Paper.pdf",
  currentPdfDocumentId: "doc-active",
  currentPdfPage: null,
  agentModel: null,
  agentApiKey: null,
  agentProvider: null,
  agentBaseUrl: null,
  agentReasoningEffort: null,
};

function uiStream(
  chunks: string[],
  headers: Record<string, string> = {},
): Response {
  return new Response(chunks.join(""), {
    headers: {
      "content-type": "text/event-stream",
      "x-vercel-ai-ui-message-stream": "v1",
      ...headers,
    },
  });
}

async function drain(source: ChatUiMessageStream): Promise<void> {
  for await (const _ of readChatSse(source)) {
    // drain stream
  }
}

test("streamChatRun exposes response request id on successful stream source", async () => {
  await withMockFetch(
    async () =>
      uiStream(
        [
          'data: {"type":"finish","finishReason":"stop"}\n\n',
          "data: [DONE]\n\n",
        ],
        { "X-Request-ID": "req_stream_success" },
      ),
    async () => {
      const source = await streamChatRun(
        "http://api.test",
        "thread-1",
        "Hello",
        context,
      );

      assert.equal(source.requestId, "req_stream_success");
      await drain(source);
    },
  );
});

test("readChatSse wraps stream parse failures with request id", async () => {
  await withMockFetch(
    async () =>
      uiStream(
        [
          'data: {"type":"start","messageId":"a1"}\n\n',
          'data: {"type":"not-a-real-ai-sdk-chunk"}\n\n',
        ],
        { "X-Request-ID": "req_stream_read" },
      ),
    async () => {
      await assert.rejects(
        drain(
          await streamChatRun("http://api.test", "thread-1", "Hello", context),
        ),
        (error) => {
          assert.equal(error instanceof ApiError, true);
          assert.equal((error as ApiError).requestId, "req_stream_read");
          return true;
        },
      );
    },
  );
});

test("readChatSse preserves non-request stream errors when no request id exists", async () => {
  await withMockFetch(
    async () =>
      uiStream([
        'data: {"type":"start","messageId":"a1"}\n\n',
        'data: {"type":"not-a-real-ai-sdk-chunk"}\n\n',
      ]),
    async () => {
      await assert.rejects(
        drain(
          await streamChatRun("http://api.test", "thread-1", "Hello", context),
        ),
        (error) => {
          assert.equal(
            error instanceof ApiError &&
              (error as ApiError).requestId !== undefined,
            false,
          );
          return true;
        },
      );
    },
  );
});

test("readChatSse preserves AbortError when request id exists", async () => {
  const abortError = new Error("The chat request was aborted.");
  abortError.name = "AbortError";
  const source: ChatUiMessageStream = {
    requestId: "req_abort",
    messages: (async function* () {
      throw abortError;
    })(),
  };

  await assert.rejects(drain(source), (error) => {
    assert.equal(error, abortError);
    assert.equal(error instanceof ApiError, false);
    assert.equal((error as Error).name, "AbortError");
    return true;
  });
});

test("streamChatRun includes request id when successful response body is empty", async () => {
  await withMockFetch(
    async () =>
      ({
        ok: true,
        body: null,
        headers: new Headers({ "X-Request-ID": "req_empty_stream" }),
      }) as Response,
    async () => {
      await assert.rejects(
        streamChatRun("http://api.test", "thread-1", "Hello", context),
        (error) => {
          assert.equal(error instanceof ApiError, true);
          assert.equal((error as ApiError).requestId, "req_empty_stream");
          assert.equal(
            (error as ApiError).message,
            "Chat stream response body is empty",
          );
          return true;
        },
      );
    },
  );
});

test("readChatSse parses AI SDK UI message stream chunks", async () => {
  await withMockFetch(
    async () =>
      uiStream([
        'data: {"type":"start","messageId":"a1","messageMetadata":{"citation_context":{"current_pdf_document_id":"doc-active"}}}\n\n',
        'data: {"type":"start-step"}\n\n',
        'data: {"type":"tool-input-available","toolCallId":"call-1","toolName":"list_project_documents","input":{},"title":"Listing documents"}\n\n',
        'data: {"type":"tool-output-available","toolCallId":"call-1","output":[]}\n\n',
        'data: {"type":"data-statement-search-source","id":"call-1","data":{"toolCallId":"call-1","document_id":"doc-active","document_title":"Active Notes","statement_index":4,"name":"Lemma 4.4","targets":[{"kind":"statement","label":"Highlight statement","page_indices":[2],"line_regions":[{"page_index":2,"bbox_2d":[1,2,3,4]}],"pdf_regions":[]}]}}\n\n',
        'data: {"type":"data-rag-sources","id":"call-rag","data":{"toolCallId":"call-rag","sources":[{"sourceId":"doc-active:chunk:chunk_001","sourceRef":"chunk_001","documentId":"doc-active","documentRef":"D1","documentTitle":"Active Notes","chunkId":"chunk_001","citationId":"doc-active:chunk:chunk_001","title":"Active Notes","pageIndices":[2],"markdownStartLine":20,"markdownEndLine":30,"line_regions":[{"page_index":2,"bbox_2d":[1,2,3,4]}],"pdf_regions":[],"snippet":"Chunk preview"}]}}\n\n',
        'data: {"type":"finish-step"}\n\n',
        'data: {"type":"text-start","id":"text-1"}\n\n',
        'data: {"type":"text-delta","id":"text-1","delta":"Hello"}\n\n',
        'data: {"type":"text-delta","id":"text-1","delta":" stream"}\n\n',
        'data: {"type":"text-end","id":"text-1"}\n\n',
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]),
    async () => {
      const source = await streamChatRun(
        "http://api.test",
        "thread-1",
        "Hello",
        context,
      );
      const snapshots = [];
      for await (const message of readChatSse(source)) {
        snapshots.push(message);
      }

      const final = snapshots.at(-1);
      assert.equal(final?.id, "a1");
      assert.equal(final?.role, "assistant");
      assert.equal(
        final?.metadata?.citation_context?.current_pdf_document_id,
        "doc-active",
      );
      assert.deepEqual(
        final?.parts.map((part) => part.type),
        [
          "step-start",
          "tool-list_project_documents",
          "data-statement-search-source",
          "data-rag-sources",
          "text",
        ],
      );
      const sourcePart = final?.parts.find(
        (part) => part.type === "data-statement-search-source",
      );
      assert.equal(
        sourcePart?.type === "data-statement-search-source"
          ? sourcePart.data.toolCallId
          : "",
        "call-1",
      );
      const ragPart = final?.parts.find(
        (part) => part.type === "data-rag-sources",
      );
      assert.equal(
        ragPart?.type === "data-rag-sources"
          ? ragPart.data.sources[0]?.sourceId
          : "",
        "doc-active:chunk:chunk_001",
      );
      const finalPart = final?.parts.at(-1);
      assert.equal(finalPart?.type, "text");
      assert.equal(
        finalPart?.type === "text" ? finalPart.text : "",
        "Hello stream",
      );
    },
  );
});

test("readChatSse accepts source and data source chunks", async () => {
  await withMockFetch(
    async () =>
      uiStream([
        'data: {"type":"start","messageId":"a1"}\n\n',
        'data: {"type":"source-url","sourceId":"src-url","url":"https://example.test/paper","title":"Paper URL"}\n\n',
        'data: {"type":"source-document","sourceId":"src-doc","mediaType":"application/pdf","title":"Paper PDF","filename":"paper.pdf"}\n\n',
        'data: {"type":"data-sources","id":"sources-1","data":[{"sourceId":"src-1","documentId":"doc-1","chunkId":"chunk-1","title":"Paper","page":4,"pageIndices":[3],"markdownStartLine":20,"markdownEndLine":30,"snippet":"Sanitized excerpt"}]}\n\n',
        'data: {"type":"text-start","id":"text-1"}\n\n',
        'data: {"type":"text-delta","id":"text-1","delta":"Cited answer"}\n\n',
        'data: {"type":"text-end","id":"text-1"}\n\n',
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]),
    async () => {
      const source = await streamChatRun(
        "http://api.test",
        "thread-1",
        "Hello",
        context,
      );
      const snapshots = [];
      for await (const message of readChatSse(source)) {
        snapshots.push(message);
      }

      const final = snapshots.at(-1);
      assert.deepEqual(
        final?.parts.map((part) => part.type),
        ["source-url", "source-document", "data-sources", "text"],
      );
      const dataPart = final?.parts.find(
        (part) => part.type === "data-sources",
      );
      assert.equal(dataPart?.type, "data-sources");
      assert.equal(
        dataPart?.type === "data-sources" ? dataPart.data[0]?.sourceId : "",
        "src-1",
      );
    },
  );
});

test("listChatThreadMessagesForApi wires decoded persisted ui parts into messages", async () => {
  await withMockFetch(
    async () =>
      new Response(
        JSON.stringify([
          {
            id: "h1",
            thread_id: "t1",
            role: "human",
            content: "Explain this",
            metadata_json: {
              selection: {
                document_id: "doc-1",
                pages: [
                  {
                    page_index: 0,
                    rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }],
                  },
                ],
                text: "Selected text",
              },
            },
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
          {
            id: "a1",
            thread_id: "t1",
            role: "ai",
            content: "Answer",
            metadata_json: {
              citation_context: {
                current_pdf_document_id: "doc-1",
              },
              ui_parts: [
                { type: "step-start" },
                { type: "text", text: 42 },
                {
                  type: "source-url",
                  sourceId: "source-1",
                  url: "https://example.test/source",
                },
                {
                  type: "tool-list_project_documents",
                  toolCallId: "call-1",
                  state: "output-available",
                  input: {},
                  output: [],
                  title: "Listing documents",
                },
                {
                  type: "data-statement-search-source",
                  id: "call-1",
                  data: {
                    toolCallId: "call-1",
                    document_id: "doc-1",
                    document_title: "Alpha Notes",
                    statement_index: 4,
                    name: "Lemma 4.4",
                    targets: [],
                  },
                },
                {
                  type: "data-rag-sources",
                  id: "call-rag",
                  data: {
                    toolCallId: "call-rag",
                    sources: [
                      {
                        sourceId: "doc-1:chunk:chunk_001",
                        sourceRef: "chunk_001",
                        documentId: "doc-1",
                        documentRef: "D1",
                        documentTitle: "Alpha Notes",
                        chunkId: "chunk_001",
                        citationId: "doc-1:chunk:chunk_001",
                        title: "Alpha Notes",
                        pageIndices: [0],
                        markdownStartLine: 10,
                        markdownEndLine: 12,
                        line_regions: [
                          { page_index: 0, bbox_2d: [1, 2, 3, 4] },
                        ],
                        pdf_regions: [],
                        snippet: "Chunk preview",
                      },
                    ],
                  },
                },
                { type: "text", text: "Persisted text", state: "done" },
                { type: "reasoning", text: "Private note", state: "done" },
              ],
            },
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
        ]),
        { headers: { "content-type": "application/json" } },
      ),
    async () => {
      const messages = await listChatThreadMessagesForApi(
        "http://api.test",
        "t1",
      );

      assert.equal(messages[0].role, "user");
      assert.equal(messages[0].metadata?.selection?.text, "Selected text");
      assert.deepEqual(messages[0].parts, [
        { type: "text", text: "Explain this" },
      ]);
      assert.equal(messages[1].role, "assistant");
      assert.equal(
        messages[1].metadata?.citation_context?.current_pdf_document_id,
        "doc-1",
      );
      assert.deepEqual(
        messages[1].parts.map((part) => part.type),
        [
          "step-start",
          "tool-list_project_documents",
          "data-statement-search-source",
          "data-rag-sources",
          "text",
          "reasoning",
          "text",
        ],
      );
      assert.equal(
        messages[1].parts[2]?.type === "data-statement-search-source"
          ? messages[1].parts[2].data.toolCallId
          : "",
        "call-1",
      );
      assert.equal(
        messages[1].parts[3]?.type === "data-rag-sources"
          ? messages[1].parts[3].data.sources[0]?.sourceId
          : "",
        "doc-1:chunk:chunk_001",
      );
      assert.equal(
        messages[1].parts[4]?.type === "text" ? messages[1].parts[4].text : "",
        "Persisted text",
      );
      assert.equal(
        messages[1].parts[5]?.type === "reasoning"
          ? messages[1].parts[5].text
          : "",
        "Private note",
      );
    },
  );
});

test("listProjectChatThreadsForApi passes pagination query params", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(
        JSON.stringify([
          {
            id: "thread-1",
            project_id: "project-1",
            title: "Thread 1",
            preview: "Thread 1",
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
        ]),
        { headers: { "content-type": "application/json" } },
      );
    },
    async () => {
      const threads = await listProjectChatThreadsForApi(
        "http://api.test",
        "project-1",
        { limit: 11, offset: 5 },
      );

      assert.equal(threads[0]?.id, "thread-1");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.listProjectChatThreads, {
          project_id: "project-1",
        })}?offset=5&limit=11`,
      );
    },
  );
});

test("createProjectChatThreadForApi creates thread without document scope", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(
        JSON.stringify({
          id: "thread-1",
          project_id: "project-1",
          title: "First question",
          preview: "First question",
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        }),
        { headers: { "content-type": "application/json" } },
      );
    },
    async () => {
      const thread = await createProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        "  First   question  ",
      );

      assert.equal(thread.id, "thread-1");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.createProjectChatThread, {
          project_id: "project-1",
        })}`,
      );
      assert.deepEqual(calls[0].jsonBody, { title: "First question" });
    },
  );
});

test("createProjectChatThreadForApi normalizes titles and keeps up to 255 characters", async () => {
  const calls: RecordedFetchRequest[] = [];
  const supportedTitle = `${"T".repeat(100)} ${"U".repeat(99)}`;
  const unnormalizedSupportedTitle = `  ${"T".repeat(100)} \n\t ${"U".repeat(99)}  `;
  const oversizedTitle = "L".repeat(300);
  const oversizedUnicodeTitle = "😀".repeat(256);

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      calls.push(request);
      const title = (request.jsonBody as { title: string }).title;
      return new Response(
        JSON.stringify({
          id: `thread-${calls.length}`,
          project_id: "project-1",
          title,
          preview: title,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        }),
        { headers: { "content-type": "application/json" } },
      );
    },
    async () => {
      await createProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        unnormalizedSupportedTitle,
      );
      await createProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        oversizedTitle,
      );
      await createProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        oversizedUnicodeTitle,
      );
      await createProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        " \n\t ",
      );
    },
  );

  assert.equal(supportedTitle.length > 80, true);
  assert.equal(supportedTitle.length <= 255, true);
  assert.equal(oversizedTitle.slice(0, 255).length, 255);
  assert.deepEqual(
    calls.map((call) => call.jsonBody),
    [
      { title: supportedTitle },
      { title: oversizedTitle.slice(0, 255) },
      { title: "😀".repeat(255) },
      { title: "New chat" },
    ],
  );
  assert.equal(
    Array.from((calls[2].jsonBody as { title: string }).title).length,
    255,
  );
});

test("getChatThreadForApi fetches a single thread with workspace state", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(
        JSON.stringify({
          id: "thread-1",
          project_id: "project-1",
          title: "Thread 1",
          preview: "Thread 1",
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
          workspaceState: {
            activeDocumentId: "doc-1",
            openDocumentIds: ["doc-1"],
            pageByDocumentId: { "doc-1": 3 },
            schemaVersion: 1,
          },
        }),
        { headers: { "content-type": "application/json" } },
      );
    },
    async () => {
      const thread = await getChatThreadForApi("http://api.test", "thread-1");

      assert.equal(thread.id, "thread-1");
      assert.equal(thread.project_id, "project-1");
      assert.deepEqual(thread.workspaceState.openDocumentIds, ["doc-1"]);
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.getChatThread, {
          thread_id: "thread-1",
        })}`,
      );
    },
  );
});

test("updateChatThreadWorkspaceStateForApi patches workspace and preserves error status", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: {},
            message: "Invalid workspace",
            request_id: "req-workspace",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    },
    async () => {
      await assert.rejects(
        updateChatThreadWorkspaceStateForApi("http://api.test", "thread-1", {
          activeDocumentId: "doc-1",
          openDocumentIds: ["doc-1"],
          pageByDocumentId: { "doc-1": 3 },
        }),
        (error) => {
          assert.equal(error instanceof ApiError, true);
          assert.equal(
            (error as ApiError).code,
            "chat_workspace_state_invalid",
          );
          assert.equal((error as ApiError).status, 422);
          return true;
        },
      );
      assert.equal(calls[0].method, "PATCH");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(
          apiRoutes.updateChatThreadWorkspaceState,
          {
            thread_id: "thread-1",
          },
        )}`,
      );
      assert.deepEqual(calls[0].jsonBody, {
        activeDocumentId: "doc-1",
        openDocumentIds: ["doc-1"],
        pageByDocumentId: { "doc-1": 3 },
      });
    },
  );
});

test("updateChatThreadTitleForApi patches the thread title", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return Response.json({
        created_at: "2026-01-01T00:00:00.000Z",
        id: "thread-1",
        preview: "My fork",
        project_id: "project-1",
        title: "My fork",
        updated_at: "2026-01-01T00:00:00.000Z",
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
          schemaVersion: 1,
        },
      });
    },
    async () => {
      const thread = await updateChatThreadTitleForApi(
        "http://api.test",
        "thread-1",
        "My fork",
      );

      assert.equal(thread.title, "My fork");
      assert.equal(calls[0].method, "PATCH");
      assert.equal(
        calls[0].url,
        "http://api.test/api/v1/chat/threads/thread-1",
      );
      assert.deepEqual(calls[0].jsonBody, { title: "My fork" });
    },
  );
});

test("deleteProjectChatThreadForApi deletes a project scoped thread", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(null, { status: 204 });
    },
    async () => {
      await deleteProjectChatThreadForApi(
        "http://api.test",
        "project-1",
        "thread-1",
      );

      assert.equal(calls[0].method, "DELETE");
      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.deleteProjectChatThread, {
          project_id: "project-1",
          thread_id: "thread-1",
        })}`,
      );
      assert.equal(calls[0].jsonBody, undefined);
    },
  );
});

test("streamChatRun posts complete PDF snapshots on repeated submits and close", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return uiStream([
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]);
    },
    async () => {
      await drain(
        await streamChatRun(
          "http://api.test",
          "thread-1",
          "With id",
          context,
          "human-1",
        ),
      );
      await drain(
        await streamChatRun("http://api.test", "thread-1", "No id", context),
      );
      await drain(
        await streamChatRun("http://api.test", "thread-1", "PDF closed", {
          ...context,
          currentPdfName: null,
          currentPdfDocumentId: null,
          currentPdfPage: null,
        }),
      );

      for (const call of calls) {
        assert.equal(call.method, "POST");
        assert.equal(
          call.url,
          `http://api.test${buildApiPath(apiRoutes.streamChatRun, {
            thread_id: "thread-1",
          })}`,
        );
      }
      assert.deepEqual(calls[0].jsonBody, {
        message: "With id",
        message_id: "human-1",
        selection: null,
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: "doc-active",
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
      assert.deepEqual(calls[1].jsonBody, {
        message: "No id",
        selection: null,
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: "doc-active",
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
      assert.deepEqual(calls[2].jsonBody, {
        message: "PDF closed",
        selection: null,
        currentPdfName: null,
        currentPdfDocumentId: null,
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
    },
  );
});

test("streamChatRun posts selection debug metrics with user selection", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return uiStream([
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]);
    },
    async () => {
      await drain(
        await streamChatRun("http://api.test", "thread-1", "With selection", {
          ...context,
          selection: {
            document_id: "doc-1",
            document_title: "Active Paper.pdf",
            pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
            text: "resolved markdown",
            debug_metrics: {
              resolution_method: "alignment",
              partial_line_expanded: true,
            },
          },
        }),
      );

      assert.deepEqual(calls[0].jsonBody, {
        message: "With selection",
        selection: {
          document_id: "doc-1",
          document_title: "Active Paper.pdf",
          pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
          text: "resolved markdown",
          debug_metrics: {
            resolution_method: "alignment",
            partial_line_expanded: true,
          },
        },
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: "doc-active",
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
    },
  );
});

test("rerunChatMessage posts rewritten run settings without selection", async () => {
  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return uiStream([
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]);
    },
    async () => {
      await drain(
        await rerunChatMessage("http://api.test", "thread-1", "ai-1", {
          project_id: "project-1",
          selection: {
            document_id: "doc-1",
            pages: [],
            text: "current selection should not be sent",
          },
          currentPdfName: "Active Paper.pdf",
          currentPdfDocumentId: "doc-1",
          currentPdfPage: {
            document_id: "doc-1",
            page_index: 2,
            page_number: 3,
          },
          agentModel: "model-a",
          agentApiKey: "key-a",
          agentProvider: "openai",
          agentBaseUrl: "https://api.example.test/v1",
          agentReasoningEffort: "low",
        }),
      );

      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.rerunChatMessageStream, {
          assistant_message_id: "ai-1",
          thread_id: "thread-1",
        })}`,
      );
      assert.deepEqual(calls[0].jsonBody, {
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: "doc-1",
        currentPdfPage: { document_id: "doc-1", page_index: 2, page_number: 3 },
        agentModel: "model-a",
        agentApiKey: "key-a",
        agentProvider: "openai",
        agentBaseUrl: "https://api.example.test/v1",
        agentReasoningEffort: "low",
      });
    },
  );
});

test("editChatMessage preserves, replaces, or clears selection explicitly", async () => {
  const calls: RecordedFetchRequest[] = [];
  const ambientSelection = {
    document_id: "doc-ambient",
    pages: [],
    text: "ambient selection",
  };
  const replacementSelection = {
    document_id: "doc-replacement",
    pages: [],
    text: "replacement selection",
  };
  const editContext = {
    project_id: "project-1",
    selection: ambientSelection,
    currentPdfName: "Active Paper.pdf",
    currentPdfDocumentId: null,
    currentPdfPage: null,
    agentModel: null,
    agentApiKey: null,
    agentProvider: null,
    agentBaseUrl: null,
    agentReasoningEffort: null,
  };
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return uiStream([
        'data: {"type":"finish","finishReason":"stop"}\n\n',
        "data: [DONE]\n\n",
      ]);
    },
    async () => {
      await drain(
        await editChatMessage(
          "http://api.test",
          "thread-1",
          "human-1",
          "Preserve selection",
          editContext,
        ),
      );
      await drain(
        await editChatMessage(
          "http://api.test",
          "thread-1",
          "human-1",
          "Replace selection",
          editContext,
          undefined,
          { kind: "replace", selection: replacementSelection },
        ),
      );
      await drain(
        await editChatMessage(
          "http://api.test",
          "thread-1",
          "human-1",
          "Clear selection",
          editContext,
          undefined,
          { kind: "clear" },
        ),
      );

      assert.equal(
        calls[0].url,
        `http://api.test${buildApiPath(apiRoutes.editChatMessageStream, {
          human_message_id: "human-1",
          thread_id: "thread-1",
        })}`,
      );
      assert.deepEqual(calls[0].jsonBody, {
        message: "Preserve selection",
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: null,
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
      assert.deepEqual(calls[1].jsonBody, {
        message: "Replace selection",
        selection: replacementSelection,
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: null,
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
      assert.deepEqual(calls[2].jsonBody, {
        message: "Clear selection",
        selection: null,
        currentPdfName: "Active Paper.pdf",
        currentPdfDocumentId: null,
        currentPdfPage: null,
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      });
    },
  );
});

test("streamChatRun exposes structured setup errors", async () => {
  await withMockFetch(
    async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "chat_turn_conflict",
            message: "Thread is busy. Wait for the active chat turn to finish.",
            details: {},
            request_id: "req_chat_conflict",
          },
        }),
        {
          status: 409,
          headers: { "content-type": "application/json" },
        },
      ),
    async () => {
      await assert.rejects(
        streamChatRun("http://api.test", "thread-1", "Busy", context),
        (error) => {
          assert.equal(error instanceof ApiError, true);
          assert.equal(
            (error as ApiError).message,
            "Thread is busy. Wait for the active chat turn to finish.",
          );
          assert.equal((error as ApiError).code, "chat_turn_conflict");
          assert.equal((error as ApiError).requestId, "req_chat_conflict");
          assert.equal((error as ApiError).status, 409);
          return true;
        },
      );
    },
  );
});
