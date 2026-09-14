import assert from "node:assert/strict";
import test from "node:test";

import {
  createProjectChatThreadForApi,
  forkChatThreadAtMessageForApi,
  getChatThreadHistoryPageForApi,
  getChatThreadContextForApi,
  getChatThreadForApi,
  listProjectChatThreadsForApi,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/errors";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { captureFetchRequest, jsonResponse, withMockFetch } from "@/test/fetch";

const apiUrl = "http://api.test";
const threadId = canonicalThreadId("thread-1");
const createdThreadId = "11111111-1111-4111-8111-111111111111";
const humanMessageId = "00000000-0000-4000-8000-000000000101";
const assistantMessageId = "00000000-0000-4000-8000-000000000102";
const earlierAssistantMessageId = "00000000-0000-4000-8000-000000000103";
const now = "2026-07-13T12:00:00.000Z";
const workspaceState = {
  activeDocumentId: "document-1",
  openDocumentIds: ["document-1"],
  pageByDocumentId: { "document-1": 4 },
};

test("context reads are keyed by revision and concrete model identity", async () => {
  let request: Awaited<ReturnType<typeof captureFetchRequest>> | undefined;
  const context = await withMockFetch(
    async (input, init) => {
      request = await captureFetchRequest(input, init);
      return jsonResponse({
        status: "unavailable",
        thread_id: threadId,
        canonical_revision: 2,
        provider_slug: "openai",
        remote_model_id: "model-a",
        reason: "accounting_unavailable",
      });
    },
    () => getChatThreadContextForApi(apiUrl, threadId, 2, "openai", "model-a"),
  );

  assert.equal(context.status, "unavailable");
  assert.ok(request);
  assert.equal(
    request.url,
    `${apiUrl}/api/v1/chat/threads/thread-1/context?canonicalRevision=2&providerSlug=openai&remoteModelId=model-a`,
  );

  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          status: "unavailable",
          thread_id: threadId,
          canonical_revision: 2,
          provider_slug: "anthropic",
          remote_model_id: "model-a",
          reason: "accounting_unavailable",
        }),
      () =>
        getChatThreadContextForApi(apiUrl, threadId, 2, "openai", "model-a"),
    ),
    /identity did not match/,
  );
});

function threadResponse(threadId = "thread-1", projectId = "project-1") {
  return {
    id: threadId,
    project_id: projectId,
    title: "Question",
    updated_at: now,
    workspaceState,
  };
}

function threadSummaryResponse(threadId = "thread-1", projectId = "project-1") {
  const { workspaceState: _workspaceState, ...summary } = threadResponse(
    threadId,
    projectId,
  );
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
  assert.deepEqual(initialized.workspaceState, workspaceState);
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
      id: threadId,
      project_id: "project-1",
      title: "Question",
      updated_at: now,
    },
  ]);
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

test("bounded canonical reads preserve stable message ids and ordered UI parts", async () => {
  let requestUrl = "";
  const compactCompletedToolPart = {
    id: "stored-tool",
    type: "tool-list_project_documents",
    toolCallId: "list-1",
    state: "output-available",
    input: { summary: "All project documents" },
    title: "Listing documents",
  };
  const page = await withMockFetch(
    async (input, init) => {
      requestUrl = (await captureFetchRequest(input, init)).url;
      return jsonResponse({
        canonical_revision: 2,
        has_more: true,
        messages: [
          {
            id: humanMessageId,
            role: "human",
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
            parts: [
              {
                id: "stored-question",
                type: "text",
                text: "Question",
                state: "done",
              },
            ],
          },
          {
            activity_segment_durations_ms: [18_000],
            id: assistantMessageId,
            parts: [
              {
                id: "stored-plan",
                type: "reasoning",
                text: "Plan.",
                state: "done",
                duration_ms: 5_000,
              },
              compactCompletedToolPart,
              {
                id: "stored-checked",
                type: "reasoning",
                text: "Checked.",
                state: "done",
                duration_ms: 3_000,
              },
              {
                id: "stored-answer",
                type: "text",
                text: "Answer",
                state: "done",
              },
            ],
            role: "ai",
          },
          {
            id: earlierAssistantMessageId,
            parts: [
              {
                id: "stored-earlier-answer",
                type: "text",
                text: "Earlier answer",
                state: "done",
              },
            ],
            role: "ai",
          },
        ],
        next_cursor: "older-page",
      });
    },
    () =>
      getChatThreadHistoryPageForApi(apiUrl, threadId, {
        before: "newer-page",
        limit: 3,
      }),
  );

  assert.equal(
    requestUrl,
    `${apiUrl}/api/v1/chat/threads/thread-1/messages?before=newer-page&limit=3`,
  );
  assert.equal(page.canonicalRevision, 2);
  assert.equal(page.hasMore, true);
  assert.equal(page.nextCursor, "older-page");
  assert.deepEqual(
    page.messages.map(({ id, role }) => ({ id, role })),
    [
      { id: humanMessageId, role: "user" },
      { id: assistantMessageId, role: "assistant" },
      { id: earlierAssistantMessageId, role: "assistant" },
    ],
  );
  assert.deepEqual(page.messages[1].parts, [
    {
      type: "reasoning",
      text: "Plan.",
      state: "done",
      providerMetadata: {
        mathReader: { durationMs: 5_000, partId: "stored-plan" },
      },
    },
    {
      type: "tool-list_project_documents",
      toolCallId: "list-1",
      callProviderMetadata: { mathReader: { partId: "stored-tool" } },
      state: "output-available",
      input: { summary: "All project documents" },
      output: null,
      title: "Listing documents",
    },
    {
      type: "reasoning",
      text: "Checked.",
      state: "done",
      providerMetadata: {
        mathReader: { durationMs: 3_000, partId: "stored-checked" },
      },
    },
    {
      type: "text",
      text: "Answer",
      state: "done",
      providerMetadata: { mathReader: { partId: "stored-answer" } },
    },
  ]);
  assert.deepEqual(page.messages[2].parts, [
    {
      type: "text",
      text: "Earlier answer",
      state: "done",
      providerMetadata: { mathReader: { partId: "stored-earlier-answer" } },
    },
  ]);
  assert.deepEqual(page.messages[0].metadata?.selections, [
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
  assert.equal(page.messages[1].metadata?.citation_context, undefined);
  assert.deepEqual(page.messages[1].metadata, {
    activity_segment_durations_ms: [18_000],
  });
});

test("history preserves inherited checkpoint action restrictions", async () => {
  const page = await withMockFetch(
    async () =>
      jsonResponse({
        canonical_revision: 2,
        has_more: false,
        next_cursor: null,
        messages: [
          {
            id: humanMessageId,
            role: "human",
            checkpoint_actions: "none",
            parts: [
              {
                id: "human-text",
                type: "text",
                text: "Inherited question",
                state: "done",
              },
            ],
          },
          {
            id: assistantMessageId,
            role: "ai",
            checkpoint_actions: "fork",
            parts: [
              {
                id: "seed-text",
                type: "text",
                text: "Seed answer",
                state: "done",
              },
            ],
          },
        ],
      }),
    () => getChatThreadHistoryPageForApi(apiUrl, threadId),
  );
  assert.equal(page.messages[0].metadata?.checkpoint_actions, "none");
  assert.equal(page.messages[1].metadata?.checkpoint_actions, "fork");
});

test("canonical reads reject an invalid server revision", async () => {
  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          canonical_revision: -1,
          has_more: false,
          messages: [],
          next_cursor: null,
        }),
      () => getChatThreadHistoryPageForApi(apiUrl, threadId),
    ),
    /canonical_revision/,
  );
});

test("history ingress rejects legacy aggregate activity timing", async () => {
  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          canonical_revision: 1,
          has_more: false,
          messages: [
            {
              activity_duration_ms: 18_000,
              id: assistantMessageId,
              parts: [
                {
                  id: "stored-answer",
                  type: "text",
                  text: "Answer",
                  state: "done",
                },
              ],
              role: "ai",
            },
          ],
          next_cursor: null,
        }),
      () => getChatThreadHistoryPageForApi(apiUrl, threadId),
    ),
  );
});

test("history ingress rejects a malformed non-citation display part", async () => {
  await assert.rejects(
    withMockFetch(
      async () =>
        jsonResponse({
          canonical_revision: 1,
          has_more: false,
          messages: [
            {
              id: assistantMessageId,
              parts: [
                {
                  type: "data-read-file-result",
                  id: "read-1",
                  data: {
                    document_title: "Notes",
                    show_document_label: false,
                    requested_offset: 1,
                    effective_limit: 10,
                    start_line: 1,
                    end_line: 2,
                    total_lines: "two",
                    preview: "text",
                  },
                },
              ],
              role: "ai",
            },
          ],
          next_cursor: null,
        }),
      () => getChatThreadHistoryPageForApi(apiUrl, threadId),
    ),
  );
});
