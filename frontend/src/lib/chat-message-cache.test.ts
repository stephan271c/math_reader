import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { Message } from "@/lib/chat-types";
import {
  appendOrReplaceHumanMessage,
  patchThreadMessages,
  setThreadMessages,
} from "@/lib/chat-message-cache";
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

test("appendOrReplaceHumanMessage appends new human messages immutably", () => {
  const messages = [assistant];

  const next = appendOrReplaceHumanMessage(messages, human);

  assert.deepEqual(next, [assistant, human]);
  assert.notEqual(next, messages);
  assert.deepEqual(messages, [assistant]);
});

test("appendOrReplaceHumanMessage replaces an existing human message by id", () => {
  const replacement: Message = {
    ...human,
    parts: [{ type: "text", text: "Updated question" }],
  };
  const messages = [human, assistant];

  const next = appendOrReplaceHumanMessage(messages, replacement);

  assert.deepEqual(next, [replacement, assistant]);
  assert.notEqual(next, messages);
});

test("appendOrReplaceHumanMessage rejects non-human messages", () => {
  assert.throws(
    () => appendOrReplaceHumanMessage([], assistant),
    /Cannot append chat message: user message is required\./,
  );
});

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
