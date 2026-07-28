import assert from "node:assert/strict";
import test from "node:test";

import {
  createProjectChatThreadForApi,
  forkChatThreadAtMessageForApi,
  getChatThreadForApi,
  listChatThreadMessagesForApi,
  listProjectChatThreadsForApi,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/errors";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { captureFetchRequest, jsonResponse, withMockFetch } from "@/test/fetch";

const apiUrl = "http://api.test";
const threadId = canonicalThreadId("thread-1");
const createdThreadId = "11111111-1111-4111-8111-111111111111";
const now = "2026-07-13T12:00:00.000Z";
const workspaceState = {
  activeDocumentId: "document-1",
  openDocumentIds: ["document-1"],
  pageByDocumentId: { "document-1": 4 },
};

function threadResponse(threadId = "thread-1", projectId = "project-1") {
  return {
    created_at: now,
    id: threadId,
    preview: "Question",
    project_id: projectId,
    title: "Question",
    updated_at: now,
    workspaceState: { ...workspaceState, schemaVersion: 1 },
  };
}

function threadSummaryResponse(threadId = "thread-1", projectId = "project-1") {
  const {
    preview: _preview,
    workspaceState: _workspaceState,
    ...summary
  } = threadResponse(threadId, projectId);
  return summary;
}

test("fork sends the current workspace as its only request body", async () => {
  let request: Awaited<ReturnType<typeof captureFetchRequest>> | undefined;
  await withMockFetch(
    async (input, init) => {
      request = await captureFetchRequest(input, init);
      return jsonResponse(threadResponse("thread-fork"), { status: 201 });
    },
    () =>
      forkChatThreadAtMessageForApi(
        apiUrl,
        threadId,
        "assistant-1",
        workspaceState,
      ),
  );

  assert.ok(request);
  assert.equal(
    request.url,
    `${apiUrl}/api/v1/chat/threads/thread-1/messages/assistant-1/fork`,
  );
  assert.deepEqual(request.jsonBody, { workspaceState });
});

test("thread creation sends one idempotency key and accepts the server UUID", async () => {
  let request: Awaited<ReturnType<typeof captureFetchRequest>> | undefined;
  let idempotencyKey: string | null = null;
  const initialized = await withMockFetch(
    async (input, init) => {
      const rawRequest =
        input instanceof Request ? input : new Request(input, init);
      idempotencyKey = rawRequest.headers.get("Idempotency-Key");
      request = await captureFetchRequest(input, init);
      return jsonResponse(threadResponse(createdThreadId));
    },
    () =>
      createProjectChatThreadForApi(
        apiUrl,
        "project-1",
        "creation-key-123456",
        {
          title: "Question",
          workspaceState,
        },
      ),
  );
  assert.equal(initialized.id, createdThreadId);
  assert.deepEqual(initialized.workspaceState, {
    ...workspaceState,
    schemaVersion: 1,
  });
  assert.ok(request);
  assert.equal(request.method, "POST");
  assert.equal(request.url, `${apiUrl}/api/v1/projects/project-1/chat/threads`);
  assert.equal(idempotencyKey, "creation-key-123456");
  assert.deepEqual(request.jsonBody, { title: "Question", workspaceState });

  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse(threadResponse("server-thread", "wrong-project")),
      () =>
        createProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "creation-key-123456",
          "Question",
        ),
    ),
    /mismatched project/,
  );
  await assert.rejects(
    withMockFetch(
      async () => jsonResponse(threadResponse("not-a-uuid")),
      () =>
        createProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "creation-key-123456",
          "Question",
        ),
    ),
    /invalid canonical UUID/,
  );
  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          ...threadResponse(createdThreadId),
          workspaceState: null,
        }),
      () =>
        createProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "creation-key-123456",
          "Question",
        ),
    ),
    (error: unknown) => {
      assert.ok(error instanceof ApiError);
      assert.match(error.message, /missing required workspaceState/);
      return true;
    },
  );
});

test("generated thread responses reject assistant-ui local ids", async () => {
  await assert.rejects(
    withMockFetch(
      async () => jsonResponse([threadSummaryResponse("__LOCALID_0")]),
      () =>
        listProjectChatThreadsForApi(apiUrl, "project-1", {
          limit: 1,
          offset: 0,
        }),
    ),
    /initialization did not settle/,
  );
});

test("thread list summaries normalize without workspace state", async () => {
  const summaries = await withMockFetch(
    async () => jsonResponse([threadSummaryResponse()]),
    () =>
      listProjectChatThreadsForApi(apiUrl, "project-1", {
        limit: 1,
        offset: 0,
      }),
  );

  assert.deepEqual(summaries, [
    {
      created_at: now,
      id: threadId,
      project_id: "project-1",
      title: "Question",
      updated_at: now,
    },
  ]);
  assert.equal("workspaceState" in summaries[0], false);
});

test("full thread detail still requires workspace state", async () => {
  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          ...threadSummaryResponse(),
        }),
      () => getChatThreadForApi(apiUrl, threadId),
    ),
    /missing required workspaceState/,
  );
});

test("canonical reads preserve stable message ids and persisted UI parts", async () => {
  const messages = await withMockFetch(
    async () =>
      jsonResponse(
        [
          {
            content: "Question",
            created_at: now,
            id: "human-1",
            metadata_json: {
              selections: [
                {
                  document_id: "document-1",
                  document_title: "Notes",
                  pages: [
                    {
                      page_index: 2,
                      rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
                    },
                  ],
                  text: "Selected theorem",
                },
              ],
            },
            role: "human",
            thread_id: "thread-1",
            updated_at: now,
          },
          {
            content: "Answer",
            created_at: now,
            id: "assistant-1",
            metadata_json: {
              ui_parts: [
                { type: "reasoning", text: "Plan.", state: "done" },
                { type: "step-start" },
                {
                  type: "tool-list_project_documents",
                  toolCallId: "list-1",
                  state: "output-available",
                  input: {},
                  output: [
                    {
                      id: "document-1",
                      title: "Notes",
                      status: "fully_indexed",
                    },
                  ],
                  title: "Listing documents",
                },
                { type: "reasoning", text: "Checked.", state: "done" },
                { type: "text", text: "Answer", state: "done" },
              ],
              citation_context: { current_pdf_document_id: null },
            },
            role: "ai",
            thread_id: "thread-1",
            updated_at: now,
          },
          {
            content: "Legacy answer",
            created_at: now,
            id: "assistant-legacy",
            metadata_json: {
              ui_parts: [{ type: "step-start" }],
            },
            role: "ai",
            thread_id: "thread-1",
            updated_at: now,
          },
        ],
        { headers: { "x-chat-canonical-revision": "2" } },
      ),
    () => listChatThreadMessagesForApi(apiUrl, threadId),
  );

  assert.equal(messages.canonicalRevision, 2);
  assert.deepEqual(
    messages.messages.map(({ id, role }) => ({ id, role })),
    [
      { id: "human-1", role: "user" },
      { id: "assistant-1", role: "assistant" },
      { id: "assistant-legacy", role: "assistant" },
    ],
  );
  assert.deepEqual(messages.messages[1].parts, [
    { type: "reasoning", text: "Plan.", state: "done" },
    { type: "step-start" },
    {
      type: "tool-list_project_documents",
      toolCallId: "list-1",
      state: "output-available",
      input: {},
      output: [{ id: "document-1", title: "Notes", status: "fully_indexed" }],
      title: "Listing documents",
    },
    { type: "reasoning", text: "Checked.", state: "done" },
    { type: "text", text: "Answer", state: "done" },
  ]);
  assert.deepEqual(messages.messages[2].parts, [
    { type: "step-start" },
    { type: "text", text: "Legacy answer", state: "done" },
  ]);
  assert.deepEqual(messages.messages[0].metadata?.selections, [
    {
      document_id: "document-1",
      document_title: "Notes",
      pages: [
        {
          page_index: 2,
          rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
        },
      ],
      text: "Selected theorem",
    },
  ]);
  assert.equal(messages.messages[1].metadata?.citation_context, undefined);
});

test("canonical reads reject a response without its server revision", async () => {
  await assert.rejects(
    withMockFetch(
      async () => jsonResponse([]),
      () => listChatThreadMessagesForApi(apiUrl, threadId),
    ),
    /missing canonical revision/,
  );
});
