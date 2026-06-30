import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { Message } from "@/lib/chat-types";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/cache/chat-message-cache";
import { queryKeys } from "@/lib/query-keys";

const apiUrl = "http://api.test";
const threadId = "thread-1";
const otherThreadId = "thread-2";

const human: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Question" }],
};

const assistant: Message = {
  id: "a1",
  role: "assistant",
  parts: [{ type: "text", text: "Answer" }],
};

test("patchThreadMessages targets exactly one thread messages key", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.threadMessages(apiUrl, threadId);
  const otherKey = queryKeys.threadMessages(apiUrl, otherThreadId);
  queryClient.setQueryData(key, [human]);
  queryClient.setQueryData(otherKey, [assistant]);

  patchThreadMessages(queryClient, apiUrl, threadId, (messages) => [
    ...messages,
    assistant,
  ]);

  assert.deepEqual(queryClient.getQueryData(key), [human, assistant]);
  assert.deepEqual(queryClient.getQueryData(otherKey), [assistant]);
});

test("patchThreadMessages treats missing cache entries as empty arrays", () => {
  const queryClient = new QueryClient();

  patchThreadMessages(queryClient, apiUrl, threadId, (messages) => [
    ...messages,
    human,
  ]);

  assert.deepEqual(queryClient.getQueryData(
    queryKeys.threadMessages(apiUrl, threadId),
  ), [human]);
});

test("setThreadMessages replaces exactly one thread messages key", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.threadMessages(apiUrl, threadId);
  const otherKey = queryKeys.threadMessages(apiUrl, otherThreadId);
  queryClient.setQueryData(key, [assistant]);
  queryClient.setQueryData(otherKey, [assistant]);

  setThreadMessages(queryClient, apiUrl, threadId, [human]);

  assert.deepEqual(queryClient.getQueryData(key), [human]);
  assert.deepEqual(queryClient.getQueryData(otherKey), [assistant]);
});
