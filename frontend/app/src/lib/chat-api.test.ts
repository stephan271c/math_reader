import test from "node:test";
import assert from "node:assert/strict";

import { readChatSse } from "./chat-api";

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
