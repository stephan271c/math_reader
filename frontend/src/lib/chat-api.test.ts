import test from "node:test";
import assert from "node:assert/strict";

import { captureFetchRequest, jsonResponse, withMockFetch } from "./test-fetch";
import {
  editChatMessageForApi,
  ensureProjectChatThreadForApi,
  listChatThreadMessagesForApi,
  regenerateChatResponseForApi,
  startChatRunForApi,
  stopCurrentChatRunForApi,
} from "./chat-api";
import type { ChatRunContext } from "./chat-scope";

const apiUrl = "http://api.test";
const now = "2026-07-13T12:00:00.000Z";

function threadResponse(threadId = "thread-1", projectId = "project-1") {
  return {
    created_at: now,
    id: threadId,
    preview: "Question",
    project_id: projectId,
    title: "Question",
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

const context: ChatRunContext = {
  agentApiKey: "secret",
  agentBaseUrl: "http://provider.test",
  agentModel: "model-1",
  agentProvider: "provider-1",
  agentReasoningEffort: "high",
  currentPdfDocumentId: "document-1",
  currentPdfName: "paper.pdf",
  currentPdfPage: {
    document_id: "document-1",
    page_index: 3,
    page_number: 4,
  },
  project_id: "project-1",
  selection: {
    document_id: "document-1",
    pages: [{ page_index: 3, rects: [] }],
    sentence_indices: null,
    source_offsets: null,
    text: "selected text",
  },
};

test("chat command adapters send one generated command with stable human identity", async () => {
  const requests: Awaited<ReturnType<typeof captureFetchRequest>>[] = [];

  await withMockFetch(
    async (input, init) => {
      requests.push(await captureFetchRequest(input, init));
      return jsonResponse(
        { humanMessageId: "human-1", threadId: "thread-1" },
        { status: 202 },
      );
    },
    async () => {
      await startChatRunForApi(
        apiUrl,
        "thread-1",
        "Explain this",
        context,
        "human-1",
      );
    },
  );

  assert.equal(requests.length, 1);
  assert.equal(requests[0].method, "POST");
  assert.equal(requests[0].url, `${apiUrl}/api/v1/chat/threads/thread-1/runs`);
  assert.deepEqual(requests[0].jsonBody, {
    agentApiKey: "secret",
    agentBaseUrl: "http://provider.test",
    agentModel: "model-1",
    agentProvider: "provider-1",
    agentReasoningEffort: "high",
    currentPdfDocumentId: "document-1",
    currentPdfName: "paper.pdf",
    currentPdfPage: context.currentPdfPage,
    message: "Explain this",
    message_id: "human-1",
    selection: context.selection,
  });
});

test("ensure thread retries malformed success with the exact caller identity", async () => {
  const requests: Awaited<ReturnType<typeof captureFetchRequest>>[] = [];

  const thread = await withMockFetch(
    async (input, init) => {
      requests.push(await captureFetchRequest(input, init));
      return requests.length === 1
        ? jsonResponse({})
        : jsonResponse(threadResponse());
    },
    () =>
      ensureProjectChatThreadForApi(
        apiUrl,
        "project-1",
        "thread-1",
        "Question",
      ),
  );

  assert.equal(thread.id, "thread-1");
  assert.equal(requests.length, 2);
  for (const request of requests) {
    assert.equal(request.method, "PUT");
    assert.equal(
      request.url,
      `${apiUrl}/api/v1/projects/project-1/chat/threads/thread-1`,
    );
    assert.deepEqual(request.jsonBody, { title: "Question" });
  }
});

test("ensure thread rejects repeated mismatched success identities", async () => {
  let calls = 0;

  await assert.rejects(
    withMockFetch(
      async () => {
        calls += 1;
        return jsonResponse(threadResponse("wrong-thread"));
      },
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
  assert.equal(calls, 2);
});

test("ensure thread does not retry a definitive request rejection", async () => {
  let calls = 0;

  await assert.rejects(
    withMockFetch(
      async () => {
        calls += 1;
        return jsonResponse(
          {
            error: {
              code: "chat_workspace_state_invalid",
              message: "Invalid workspace.",
              request_id: "request-1",
            },
          },
          { status: 422 },
        );
      },
      () =>
        ensureProjectChatThreadForApi(
          apiUrl,
          "project-1",
          "thread-1",
          "Question",
        ),
    ),
    /Invalid workspace/,
  );
  assert.equal(calls, 1);
});

test("edit selection mutation distinguishes preserve, replace, and clear", async () => {
  const bodies: unknown[] = [];
  await withMockFetch(
    async (input, init) => {
      bodies.push((await captureFetchRequest(input, init)).jsonBody);
      return jsonResponse(
        { humanMessageId: "human-1", threadId: "thread-1" },
        { status: 202 },
      );
    },
    async () => {
      await editChatMessageForApi(
        apiUrl,
        "thread-1",
        "human-1",
        "preserve",
        context,
      );
      await editChatMessageForApi(
        apiUrl,
        "thread-1",
        "human-1",
        "replace",
        context,
        undefined,
        { kind: "replace", selection: context.selection! },
      );
      await editChatMessageForApi(
        apiUrl,
        "thread-1",
        "human-1",
        "clear",
        context,
        undefined,
        { kind: "clear" },
      );
    },
  );

  assert.equal(Object.hasOwn(bodies[0] as object, "selection"), false);
  assert.deepEqual(
    (bodies[1] as { selection: unknown }).selection,
    context.selection,
  );
  assert.equal((bodies[2] as { selection: unknown }).selection, null);
});

test("regenerate sends only settings and the backend-provided tail precondition", async () => {
  let request: Awaited<ReturnType<typeof captureFetchRequest>> | undefined;
  await withMockFetch(
    async (input, init) => {
      request = await captureFetchRequest(input, init);
      return jsonResponse(
        { humanMessageId: "human-1", threadId: "thread-1" },
        { status: 202 },
      );
    },
    async () => {
      await regenerateChatResponseForApi(
        apiUrl,
        "thread-1",
        "human-1",
        "assistant-1",
        {
          agentApiKey: context.agentApiKey,
          agentBaseUrl: context.agentBaseUrl,
          agentModel: context.agentModel,
          agentProvider: context.agentProvider,
          agentReasoningEffort: "high",
        },
      );
    },
  );

  assert.ok(request);
  assert.equal(
    request.url,
    `${apiUrl}/api/v1/chat/threads/thread-1/messages/human-1/regenerate`,
  );
  assert.deepEqual(request.jsonBody, {
    agentApiKey: "secret",
    agentBaseUrl: "http://provider.test",
    agentModel: "model-1",
    agentProvider: "provider-1",
    agentReasoningEffort: "high",
    expected_assistant_message_id: "assistant-1",
  });
});

test("stop uses the generated current-run command", async () => {
  let request: Awaited<ReturnType<typeof captureFetchRequest>> | undefined;
  await withMockFetch(
    async (input, init) => {
      request = await captureFetchRequest(input, init);
      return new Response(null, { status: 204 });
    },
    () => stopCurrentChatRunForApi(apiUrl, "thread-1"),
  );

  assert.ok(request);
  assert.equal(request.method, "DELETE");
  assert.equal(
    request.url,
    `${apiUrl}/api/v1/chat/threads/thread-1/runs/current`,
  );
});

test("canonical message reads convert only persisted backend messages", async () => {
  const messages = await withMockFetch(
    async () =>
      jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: null,
          role: "human",
          thread_id: "thread-1",
          updated_at: now,
        },
        {
          content: "Answer",
          created_at: now,
          id: "assistant-1",
          metadata_json: null,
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
});
