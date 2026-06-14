import test from "node:test";
import assert from "node:assert/strict";

import type { Message } from "@/lib/chat-types";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatUiMessageStream } from "@/lib/chat-api";
import {
  requireSubmitHumanMessage,
  startValidatedChatEdit,
  startValidatedChatRerun,
} from "@/providers/stream-contracts";
import {
  startStreamProviderChatEdit,
  startStreamProviderChatRerun,
} from "@/providers/stream-provider-actions";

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

const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  project_id: "project-1",
  selection: null,
};

const emptyStream: ChatUiMessageStream = {
  messages: (async function* () {})(),
};

test("stream provider submit contract requires a human message", () => {
  assert.throws(
    () => requireSubmitHumanMessage({ messages: [assistant] }),
    /Cannot submit chat run: user message is required\./,
  );
});

test("stream provider rerun contract does not start request for missing target", () => {
  let startedRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatRerun({
        assistantMessageId: "missing",
        messages: [human, assistant],
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        startRequest: () => {
          startedRequest = true;
        },
      }),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );

  assert.equal(startedRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider rerun contract does not start request for wrong-role target", () => {
  let startedRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatRerun({
        assistantMessageId: "h1",
        messages: [human, assistant],
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        startRequest: () => {
          startedRequest = true;
        },
      }),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );

  assert.equal(startedRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider rerun contract applies local state before starting request", () => {
  const events: string[] = [];

  startValidatedChatRerun({
    assistantMessageId: "a1",
    messages: [human, assistant],
    setMessages: (messages) => {
      events.push(
        `messages:${messages.map((message) => message.id).join(",")}`,
      );
    },
    startRequest: () => {
      events.push("request");
    },
  });

  assert.deepEqual(events, ["messages:h1", "request"]);
});

test("stream provider edit contract does not start request for missing target", () => {
  let startedRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatEdit({
        content: "Edited",
        humanMessageId: "missing",
        messages: [human, assistant],
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        startRequest: () => {
          startedRequest = true;
        },
      }),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );

  assert.equal(startedRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider edit contract does not start request for wrong-role target", () => {
  let startedRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatEdit({
        content: "Edited",
        humanMessageId: "a1",
        messages: [human, assistant],
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        startRequest: () => {
          startedRequest = true;
        },
      }),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );

  assert.equal(startedRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider rerun orchestration does not invoke backend request for missing target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;

  assert.throws(
    () =>
      startStreamProviderChatRerun({
        apiUrl: "http://api.test",
        assistantMessageId: "missing",
        context,
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        rerunChatMessageRequest: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: () => {
          throw new Error("setMessages should not run");
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
});

test("stream provider rerun orchestration does not invoke backend request for wrong-role target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;

  assert.throws(
    () =>
      startStreamProviderChatRerun({
        apiUrl: "http://api.test",
        assistantMessageId: "h1",
        context,
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        rerunChatMessageRequest: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: () => {
          throw new Error("setMessages should not run");
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
});

test("stream provider edit orchestration does not invoke backend request for missing target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;

  assert.throws(
    () =>
      startStreamProviderChatEdit({
        apiUrl: "http://api.test",
        content: "Edited",
        context,
        editChatMessageRequest: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        humanMessageId: "missing",
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: () => {
          throw new Error("setMessages should not run");
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
});

test("stream provider edit orchestration does not invoke backend request for wrong-role target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;

  assert.throws(
    () =>
      startStreamProviderChatEdit({
        apiUrl: "http://api.test",
        content: "Edited",
        context,
        editChatMessageRequest: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        humanMessageId: "a1",
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: () => {
          throw new Error("setMessages should not run");
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
});
