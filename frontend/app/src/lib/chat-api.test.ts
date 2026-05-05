import test from "node:test";
import assert from "node:assert/strict";

import { fetchChatMessages, readChatSse } from "./chat-api";

test("readChatSse parses chat stream events", async () => {
  const response = new Response(
    [
      'event: message_start\ndata: {"id":"a1"}\n\n',
      'event: step_start\ndata: {"id":"s1","title":"Retrieving context"}\n\n',
      'event: step_end\ndata: {"id":"s1","title":"Retrieving context"}\n\n',
      'event: text_delta\ndata: {"delta":"Hello"}\n\n',
      'event: text_delta\ndata: {"delta":" stream"}\n\n',
      'event: done\ndata: {}\n\n',
    ].join(""),
  );

  const events = [];
  for await (const event of readChatSse(response)) {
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
});

test("fetchChatMessages preserves human selection metadata", async () => {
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
    const messages = await fetchChatMessages("http://api.test", "t1");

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
