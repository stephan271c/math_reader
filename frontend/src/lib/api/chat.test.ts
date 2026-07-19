import test from "node:test";
import assert from "node:assert/strict";

import {
  captureFetchRequest,
  jsonResponse,
  requestFromInput,
  withMockFetch,
} from "@/test/fetch";
import {
  editChatMessageForApi,
  ensureProjectChatThreadForApi,
  forkChatThreadAtMessageForApi,
  listChatThreadMessagesForApi,
  regenerateChatResponseForApi,
  startChatRunForApi,
  stopCurrentChatRunForApi,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/errors";
import type { AgentSettingsInput, ChatRunContext } from "@/lib/chat/scope";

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
  selections: [
    {
      document_id: "document-1",
      pages: [{ page_index: 3, rects: [] }],
      sentence_indices: null,
      source_offsets: null,
      text: "selected text",
    },
  ],
};

const agentSettings: AgentSettingsInput = {
  agentApiKey: "secret",
  agentBaseUrl: "http://provider.test",
  agentModel: "model-1",
  agentProvider: "provider-1",
  agentReasoningEffort: "high",
};

const workspaceState = {
  activeDocumentId: "document-1",
  openDocumentIds: ["document-1", "document-2"],
  pageByDocumentId: { "document-1": 4, "document-2": 9 },
};

const admissionCommands = [
  {
    name: "start",
    run: (threadId: string, humanMessageId: string, signal?: AbortSignal) =>
      startChatRunForApi({
        apiUrl,
        context,
        humanMessageId,
        message: "Explain this",
        signal,
        threadId,
        workspaceState,
      }),
  },
  {
    name: "edit",
    run: (threadId: string, humanMessageId: string, signal?: AbortSignal) =>
      editChatMessageForApi({
        apiUrl,
        context,
        humanMessageId,
        message: "Revised question",
        signal,
        threadId,
        workspaceState,
      }),
  },
  {
    name: "regenerate",
    run: (threadId: string, humanMessageId: string, signal?: AbortSignal) =>
      regenerateChatResponseForApi({
        apiUrl,
        expectedAssistantMessageId: "assistant-1",
        humanMessageId,
        settings: agentSettings,
        signal,
        threadId,
      }),
  },
] as const;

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
      await startChatRunForApi({
        apiUrl,
        context,
        humanMessageId: "human-1",
        message: "Explain this",
        threadId: "thread-1",
        workspaceState,
      });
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
    message: "Explain this",
    message_id: "human-1",
    selections: context.selections,
    workspaceState,
  });
  assert.equal("currentPdfName" in requests[0].jsonBody!, false);
  assert.equal("currentPdfDocumentId" in requests[0].jsonBody!, false);
  assert.equal("currentPdfPage" in requests[0].jsonBody!, false);
  assert.equal("project_id" in requests[0].jsonBody!, false);
});

test("start serialization preserves empty, same-document, and cross-document selection order", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const first = context.selections[0]!;
  const secondSameDocument = { ...first, text: "second from document one" };
  const crossDocument = {
    ...first,
    document_id: "document-2",
    text: "from document two",
  };

  await withMockFetch(
    async (input, init) => {
      bodies.push(
        (await captureFetchRequest(input, init)).jsonBody as Record<
          string,
          unknown
        >,
      );
      return jsonResponse(
        { humanMessageId: "human-1", threadId: "thread-1" },
        { status: 202 },
      );
    },
    async () => {
      for (const selections of [
        [],
        [first, secondSameDocument],
        [first, crossDocument],
      ]) {
        await startChatRunForApi({
          apiUrl,
          context: { ...context, selections },
          humanMessageId: "human-1",
          message: "Compare",
          threadId: "thread-1",
          workspaceState,
        });
      }
    },
  );

  assert.deepEqual(
    bodies.map((body) => body.selections),
    [[], [first, secondSameDocument], [first, crossDocument]],
  );
  assert.equal(
    bodies.every((body) => !("selection" in body)),
    true,
  );
});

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

for (const command of admissionCommands) {
  test(`${command.name} returns an admission with matching requested identities`, async () => {
    const admission = await withMockFetch(
      async () =>
        jsonResponse(
          {
            humanMessageId: "human-requested",
            threadId: "thread-requested",
          },
          { status: 202 },
        ),
      () => command.run("thread-requested", "human-requested"),
    );

    assert.deepEqual(admission, {
      humanMessageId: "human-requested",
      threadId: "thread-requested",
    });
  });

  for (const mismatch of [
    {
      name: "thread",
      response: {
        humanMessageId: "human-requested",
        threadId: "thread-returned",
      },
    },
    {
      name: "human message",
      response: {
        humanMessageId: "human-returned",
        threadId: "thread-requested",
      },
    },
  ] as const) {
    test(`${command.name} rejects a mismatched ${mismatch.name} identity after one command`, async () => {
      let calls = 0;

      await assert.rejects(
        withMockFetch(
          async () => {
            calls += 1;
            return jsonResponse(mismatch.response, { status: 202 });
          },
          () => command.run("thread-requested", "human-requested"),
        ),
        (error: unknown) => {
          assert.ok(error instanceof ApiError);
          assert.equal(
            error.message,
            "Chat admission returned mismatched identity.",
          );
          return true;
        },
      );
      assert.equal(calls, 1);
    });
  }

  test(`${command.name} forwards its abort signal to the generated command`, async () => {
    const controller = new AbortController();
    let requestSignal: AbortSignal | undefined;

    await withMockFetch(
      async (input, init) => {
        requestSignal = (await requestFromInput(input, init)).signal;
        return jsonResponse(
          {
            humanMessageId: "human-requested",
            threadId: "thread-requested",
          },
          { status: 202 },
        );
      },
      () =>
        command.run("thread-requested", "human-requested", controller.signal),
    );

    assert.ok(requestSignal);
    assert.equal(requestSignal.aborted, false);
    controller.abort();
    assert.equal(requestSignal.aborted, true);
  });
}

test("thread response normalization preserves valid workspace state and rejects nullish state", async () => {
  const validWorkspaceState = {
    activeDocumentId: "document-1",
    openDocumentIds: ["document-1"],
    pageByDocumentId: { "document-1": 4 },
    schemaVersion: 1,
  };
  const normalized = await withMockFetch(
    async () =>
      jsonResponse({
        ...threadResponse(),
        workspaceState: validWorkspaceState,
      }),
    () =>
      ensureProjectChatThreadForApi(
        apiUrl,
        "project-1",
        "thread-1",
        "Question",
      ),
  );
  assert.deepEqual(normalized.workspaceState, validWorkspaceState);

  for (const workspaceState of [undefined, null]) {
    let calls = 0;
    await assert.rejects(
      withMockFetch(
        async () => {
          calls += 1;
          return jsonResponse({ ...threadResponse(), workspaceState });
        },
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
        assert.equal(
          error.message,
          "Failed to normalize chat thread response: missing required workspaceState.",
        );
        return true;
      },
    );
    assert.equal(calls, 1);
  }
});

test("ensure thread rejects a mismatched success identity after one command", async () => {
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
  assert.equal(calls, 1);
});

test("ensure thread returns a definitive request rejection after one command", async () => {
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

test("edit selections mutation distinguishes preserve, replace, and clear", async () => {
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
      await editChatMessageForApi({
        apiUrl,
        context,
        humanMessageId: "human-1",
        message: "preserve",
        threadId: "thread-1",
        workspaceState,
      });
      await editChatMessageForApi({
        apiUrl,
        context,
        humanMessageId: "human-1",
        message: "replace",
        selectionsMutation: {
          kind: "replace",
          selections: context.selections,
        },
        threadId: "thread-1",
        workspaceState,
      });
      await editChatMessageForApi({
        apiUrl,
        context,
        humanMessageId: "human-1",
        message: "clear",
        selectionsMutation: { kind: "clear" },
        threadId: "thread-1",
        workspaceState,
      });
    },
  );

  assert.equal(Object.hasOwn(bodies[0] as object, "selections"), false);
  assert.deepEqual(
    (bodies[0] as { workspaceState: unknown }).workspaceState,
    workspaceState,
  );
  assert.deepEqual(
    (bodies[1] as { selections: unknown }).selections,
    context.selections,
  );
  assert.deepEqual(
    (bodies[1] as { workspaceState: unknown }).workspaceState,
    workspaceState,
  );
  assert.deepEqual((bodies[2] as { selections: unknown }).selections, []);
  assert.deepEqual(
    (bodies[2] as { workspaceState: unknown }).workspaceState,
    workspaceState,
  );
  assert.equal(
    bodies.every((body) => !("project_id" in (body as object))),
    true,
  );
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
      await regenerateChatResponseForApi({
        apiUrl,
        expectedAssistantMessageId: "assistant-1",
        humanMessageId: "human-1",
        settings: {
          agentApiKey: context.agentApiKey,
          agentBaseUrl: context.agentBaseUrl,
          agentModel: context.agentModel,
          agentProvider: context.agentProvider,
          agentReasoningEffort: "high",
        },
        threadId: "thread-1",
      });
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

test("regenerate preserves a null expected assistant precondition", async () => {
  let body: unknown;
  await withMockFetch(
    async (input, init) => {
      body = (await captureFetchRequest(input, init)).jsonBody;
      return jsonResponse(
        { humanMessageId: "human-1", threadId: "thread-1" },
        { status: 202 },
      );
    },
    () =>
      regenerateChatResponseForApi({
        apiUrl,
        expectedAssistantMessageId: null,
        humanMessageId: "human-1",
        settings: agentSettings,
        threadId: "thread-1",
      }),
  );

  assert.equal(
    (body as { expected_assistant_message_id: unknown })
      .expected_assistant_message_id,
    null,
  );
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
          metadata_json: {
            selections: [
              {
                document_id: "document-1",
                document_title: "Topology Notes",
                pages: [
                  {
                    page_index: 3,
                    rects: [{ x0: 10, y0: 20, x1: 110, y1: 40 }],
                  },
                ],
                sentence_indices: [4, 5],
                source_offsets: { start: 120, end: 180 },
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
            citation_context: {
              current_pdf_document_id: "document-1",
            },
            ui_parts: [
              {
                type: "reasoning",
                text: "Check the selected theorem.",
                state: "done",
              },
              {
                type: "tool-list_project_documents",
                toolCallId: "tool-1",
                state: "output-available",
                input: {},
                output: [
                  {
                    id: "document-1",
                    title: "Topology Notes",
                    status: "fully_indexed",
                  },
                ],
                title: "Listing documents",
              },
            ],
          },
          role: "ai",
          thread_id: "thread-1",
          updated_at: now,
        },
      ]),
    () => listChatThreadMessagesForApi(apiUrl, "thread-1"),
  );

  assert.deepEqual(messages, [
    {
      id: "human-1",
      role: "user",
      metadata: {
        backend_message_id: "human-1",
        selections: [
          {
            document_id: "document-1",
            document_title: "Topology Notes",
            pages: [
              {
                page_index: 3,
                rects: [{ x0: 10, y0: 20, x1: 110, y1: 40 }],
              },
            ],
            sentence_indices: [4, 5],
            source_offsets: { start: 120, end: 180 },
            text: "Selected theorem",
          },
        ],
      },
      parts: [{ type: "text", text: "Question" }],
    },
    {
      id: "assistant-1",
      role: "assistant",
      metadata: {
        backend_message_id: "assistant-1",
        citation_context: {
          current_pdf_document_id: "document-1",
        },
      },
      parts: [
        {
          type: "reasoning",
          text: "Check the selected theorem.",
          state: "done",
        },
        {
          type: "tool-list_project_documents",
          toolCallId: "tool-1",
          state: "output-available",
          input: {},
          output: [
            {
              id: "document-1",
              title: "Topology Notes",
              status: "fully_indexed",
            },
          ],
          title: "Listing documents",
        },
        { type: "text", text: "Answer", state: "done" },
      ],
    },
  ]);
});
