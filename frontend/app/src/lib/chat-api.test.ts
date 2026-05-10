import test from "node:test";
import assert from "node:assert/strict";

import {
  editChatMessage,
  listChatThreadMessagesForApi,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  type ChatSseStream,
} from "./chat-api";

type FetchCall = {
  body: unknown;
  url: string;
};

const context = {
  project_id: "project-1",
  document_ids: [],
  selection: null,
  currentPdfName: "Active Paper.pdf",
  agentModel: null,
  agentApiKey: null,
  agentProvider: null,
  agentBaseUrl: null,
  agentReasoningEffort: null,
};

async function captureJsonCall(input: RequestInfo | URL): Promise<FetchCall> {
  const request = input instanceof Request ? input : new Request(input);
  const text = await request.clone().text();
  return {
    url: request.url,
    body: text ? JSON.parse(text) : undefined,
  };
}

async function drain(source: ChatSseStream): Promise<void> {
  for await (const _ of readChatSse(source)) {
    // drain stream
  }
}

test("readChatSse parses generated Hey API chat stream events", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(
      [
        'event: message_start\ndata: {"id":"a1"}\n\n',
        'event: step_start\ndata: {"id":"s1","title":"Retrieving context"}\n\n',
        'event: step_end\ndata: {"id":"s1","title":"Retrieving context"}\n\n',
        'event: text_delta\ndata: {"delta":"Hello"}\n\n',
        'event: text_delta\ndata: {"delta":" stream"}\n\n',
        "event: done\ndata: {}\n\n",
      ].join(""),
      { headers: { "content-type": "text/event-stream" } },
    );

  try {
    const source = await streamChatRun(
      "http://api.test",
      "thread-1",
      "Hello",
      context,
    );
    const events = [];
    for await (const event of readChatSse(source)) {
      events.push(event);
    }

    assert.deepEqual(events, [
      { event: "message_start", data: { id: "a1" } },
      { event: "step_start", data: { id: "s1", title: "Retrieving context" } },
      { event: "step_end", data: { id: "s1", title: "Retrieving context" } },
      { event: "text_delta", data: { delta: "Hello" } },
      { event: "text_delta", data: { delta: " stream" } },
      { event: "done", data: {} },
    ]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("listChatThreadMessagesForApi preserves human selection metadata", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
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
          metadata_json: null,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        },
      ]),
      { headers: { "content-type": "application/json" } },
    );

  try {
    const messages = await listChatThreadMessagesForApi("http://api.test", "t1");

    assert.deepEqual(messages[0], {
      id: "h1",
      type: "human",
      content: "Explain this",
      metadata: {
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
    });
    assert.deepEqual(messages[1], {
      id: "a1",
      type: "ai",
      content: "Answer",
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("streamChatRun posts optional client human message id through generated SDK", async () => {
  const originalFetch = globalThis.fetch;
  const calls: FetchCall[] = [];
  globalThis.fetch = async (input) => {
    calls.push(await captureJsonCall(input));
    return new Response("", { headers: { "content-type": "text/event-stream" } });
  };

  try {
    await drain(
      await streamChatRun(
        "http://api.test",
        "thread-1",
        "With id",
        context,
        "human-1",
      ),
    );
    await drain(await streamChatRun("http://api.test", "thread-1", "No id", context));

    assert.deepEqual(calls[0].body, {
      message: "With id",
      message_id: "human-1",
      document_ids: [],
      selection: null,
      currentPdfName: "Active Paper.pdf",
      agentModel: null,
      agentApiKey: null,
      agentProvider: null,
      agentBaseUrl: null,
      agentReasoningEffort: null,
    });
    assert.deepEqual(calls[1].body, {
      message: "No id",
      document_ids: [],
      selection: null,
      currentPdfName: "Active Paper.pdf",
      agentModel: null,
      agentApiKey: null,
      agentProvider: null,
      agentBaseUrl: null,
      agentReasoningEffort: null,
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("rerunChatMessage posts rewritten run settings without selection", async () => {
  const originalFetch = globalThis.fetch;
  const calls: FetchCall[] = [];
  globalThis.fetch = async (input) => {
    calls.push(await captureJsonCall(input));
    return new Response("", { headers: { "content-type": "text/event-stream" } });
  };

  try {
    await drain(
      await rerunChatMessage("http://api.test", "thread-1", "ai-1", {
        project_id: "project-1",
        document_ids: ["doc-1"],
        selection: {
          document_id: "doc-1",
          pages: [],
          text: "current selection should not be sent",
        },
        currentPdfName: "Active Paper.pdf",
        agentModel: "model-a",
        agentApiKey: "key-a",
        agentProvider: "openai",
        agentBaseUrl: "https://api.example.test/v1",
        agentReasoningEffort: "low",
      }),
    );

    assert.equal(
      calls[0].url,
      "http://api.test/api/v1/chat/threads/thread-1/messages/ai-1/rerun/stream",
    );
    assert.deepEqual(calls[0].body, {
      document_ids: ["doc-1"],
      currentPdfName: "Active Paper.pdf",
      agentModel: "model-a",
      agentApiKey: "key-a",
      agentProvider: "openai",
      agentBaseUrl: "https://api.example.test/v1",
      agentReasoningEffort: "low",
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("editChatMessage posts edited text and rewritten run settings", async () => {
  const originalFetch = globalThis.fetch;
  const calls: FetchCall[] = [];
  globalThis.fetch = async (input) => {
    calls.push(await captureJsonCall(input));
    return new Response("", { headers: { "content-type": "text/event-stream" } });
  };

  try {
    await drain(
      await editChatMessage("http://api.test", "thread-1", "human-1", "Edited", {
        project_id: "project-1",
        document_ids: [],
        selection: null,
        currentPdfName: "Active Paper.pdf",
        agentModel: null,
        agentApiKey: null,
        agentProvider: null,
        agentBaseUrl: null,
        agentReasoningEffort: null,
      }),
    );

    assert.equal(
      calls[0].url,
      "http://api.test/api/v1/chat/threads/thread-1/messages/human-1/edit/stream",
    );
    assert.deepEqual(calls[0].body, {
      message: "Edited",
      document_ids: [],
      currentPdfName: "Active Paper.pdf",
      agentModel: null,
      agentApiKey: null,
      agentProvider: null,
      agentBaseUrl: null,
      agentReasoningEffort: null,
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});
