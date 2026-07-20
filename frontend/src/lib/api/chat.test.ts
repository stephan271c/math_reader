import assert from "node:assert/strict";
import test from "node:test";

import {
  ensureProjectChatThreadForApi,
  forkChatThreadAtMessageForApi,
  listChatThreadMessagesForApi,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/errors";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
} from "@/test/fetch";

const apiUrl = "http://api.test";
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
        "thread-1",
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

test("thread initialization validates returned identity and workspace", async () => {
  const initialized = await withMockFetch(
    async () => jsonResponse(threadResponse()),
    () =>
      ensureProjectChatThreadForApi(
        apiUrl,
        "project-1",
        "thread-1",
        { title: "Question", workspaceState },
      ),
  );
  assert.deepEqual(initialized.workspaceState, {
    ...workspaceState,
    schemaVersion: 1,
  });

  await assert.rejects(
    withMockFetch(
      async () => jsonResponse(threadResponse("wrong-thread")),
      () =>
        ensureProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "thread-1",
          "Question",
        ),
    ),
    /mismatched identity/,
  );
  await assert.rejects(
    withMockFetch(
      async () => jsonResponse({ ...threadResponse(), workspaceState: null }),
      () =>
        ensureProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "thread-1",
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

test("canonical reads preserve stable message ids and persisted UI parts", async () => {
  const messages = await withMockFetch(
    async () =>
      jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: { selections: [] },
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
              { type: "reasoning", text: "Checked.", state: "done" },
            ],
          },
          role: "ai",
          thread_id: "thread-1",
          updated_at: now,
        },
      ]),
    () => listChatThreadMessagesForApi(apiUrl, "thread-1"),
  );

  assert.deepEqual(
    messages.map(({ id, role }) => ({ id, role })),
    [
      { id: "human-1", role: "user" },
      { id: "assistant-1", role: "assistant" },
    ],
  );
  assert.deepEqual(messages[1].parts, [
    { type: "reasoning", text: "Checked.", state: "done" },
    { type: "text", text: "Answer", state: "done" },
  ]);
});
