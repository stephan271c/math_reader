import test from "node:test";
import assert from "node:assert/strict";

import {
  buildEditChatMessageStreamUrl,
  buildRerunChatMessageStreamUrl,
  buildStreamChatRunUrl,
} from "./api-routes";

test("chat stream route builders produce contract URLs", () => {
  assert.equal(
    buildStreamChatRunUrl("http://api.test", { thread_id: "thread-1" }),
    "http://api.test/api/v1/chat/threads/thread-1/runs/stream",
  );
  assert.equal(
    buildRerunChatMessageStreamUrl("http://api.test", {
      assistant_message_id: "assistant-1",
      thread_id: "thread-1",
    }),
    "http://api.test/api/v1/chat/threads/thread-1/messages/assistant-1/rerun/stream",
  );
  assert.equal(
    buildEditChatMessageStreamUrl("http://api.test", {
      human_message_id: "human-1",
      thread_id: "thread-1",
    }),
    "http://api.test/api/v1/chat/threads/thread-1/messages/human-1/edit/stream",
  );
});
