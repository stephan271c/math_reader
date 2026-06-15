import test from "node:test";
import assert from "node:assert/strict";

import type { ChatUiMessageStream } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { Message } from "@/lib/chat-types";
import { startValidatedChatMutation } from "@/providers/stream-provider-actions";
import {
  buildValidatedChatEditMessages,
  buildValidatedChatRerunMessages,
  requireSubmitHumanMessage,
} from "@/providers/stream-contracts";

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

test("stream provider rerun contract rejects missing target before side effects", () => {
  assert.throws(
    () =>
      buildValidatedChatRerunMessages({
        assistantMessageId: "missing",
        messages: [human, assistant],
      }),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );
});

test("stream provider rerun contract rejects wrong-role target before side effects", () => {
  assert.throws(
    () =>
      buildValidatedChatRerunMessages({
        assistantMessageId: "h1",
        messages: [human, assistant],
      }),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );
});

test("stream provider rerun contract computes local state for valid target", () => {
  assert.deepEqual(
    buildValidatedChatRerunMessages({
      assistantMessageId: "a1",
      messages: [human, assistant],
    }),
    [human],
  );
});

test("stream provider edit contract rejects missing target before side effects", () => {
  assert.throws(
    () =>
      buildValidatedChatEditMessages({
        content: "Edited",
        humanMessageId: "missing",
        messages: [human, assistant],
      }),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );
});

test("stream provider edit contract rejects wrong-role target before side effects", () => {
  assert.throws(
    () =>
      buildValidatedChatEditMessages({
        content: "Edited",
        humanMessageId: "a1",
        messages: [human, assistant],
      }),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );
});

test("stream provider edit contract computes local state for valid target", () => {
  assert.deepEqual(
    buildValidatedChatEditMessages({
      content: "Edited",
      humanMessageId: "h1",
      messages: [human, assistant],
    }),
    [{ id: "h1", role: "user", parts: [{ type: "text", text: "Edited" }] }],
  );
});

test("stream provider mutation does not start request for invalid rerun target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatMutation({
        context,
        getNextMessages: (messages) =>
          buildValidatedChatRerunMessages({
            assistantMessageId: "missing",
            messages,
          }),
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for wrong-role rerun target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatMutation({
        context,
        getNextMessages: (messages) =>
          buildValidatedChatRerunMessages({
            assistantMessageId: "h1",
            messages,
          }),
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for missing edit target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatMutation({
        context,
        getNextMessages: (messages) =>
          buildValidatedChatEditMessages({
            content: "Edited",
            humanMessageId: "missing",
            messages,
          }),
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for invalid edit target", () => {
  let startedStreaming = false;
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startValidatedChatMutation({
        context,
        getNextMessages: (messages) =>
          buildValidatedChatEditMessages({
            content: "Edited",
            humanMessageId: "a1",
            messages,
          }),
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream;
        },
        runStreamingRequest: (start) => {
          startedStreaming = true;
          void start(new AbortController().signal);
        },
        setMessages: (messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );

  assert.equal(startedStreaming, false);
  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation applies local state before starting request", () => {
  const events: string[] = [];

  startValidatedChatMutation({
    context,
    getNextMessages: (messages) =>
      buildValidatedChatRerunMessages({
        assistantMessageId: "a1",
        messages,
      }),
    lastSentPdfContextByThread: new Map(),
    messages: [human, assistant],
    request: async () => {
      events.push("backend");
      return emptyStream;
    },
    runStreamingRequest: () => {
      events.push("request");
    },
    setMessages: (messages) => {
      events.push(
        `messages:${messages.map((message) => message.id).join(",")}`,
      );
    },
    threadId: "thread-1",
  });

  assert.deepEqual(events, ["messages:h1", "request"]);
});

test("stream provider mutation restores previous messages on request failure", () => {
  let onError: (() => void) | undefined;
  let appliedMessages: Message[] | undefined;
  const previousMessages = [human, assistant];

  startValidatedChatMutation({
    context,
    getNextMessages: (messages) =>
      buildValidatedChatRerunMessages({
        assistantMessageId: "a1",
        messages,
      }),
    lastSentPdfContextByThread: new Map(),
    messages: previousMessages,
    request: async () => emptyStream,
    runStreamingRequest: (_start, options) => {
      onError = options?.onError;
    },
    setMessages: (messages) => {
      appliedMessages = messages;
    },
    threadId: "thread-1",
  });

  assert.deepEqual(appliedMessages, [human]);
  onError?.();
  assert.equal(appliedMessages, previousMessages);
});

test("stream provider mutation updates PDF snapshot after backend request starts", async () => {
  const previousSnapshot: ChatPdfContextSnapshot = {
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Old.pdf",
    currentPdfPage: null,
  };
  const lastSentPdfContextByThread = new Map<string, ChatPdfContextSnapshot>([
    ["thread-1", previousSnapshot],
  ]);
  let requestContext: ChatRunContext | undefined;

  startValidatedChatMutation({
    context: {
      ...context,
      currentPdfDocumentId: "doc-2",
      currentPdfName: "New.pdf",
      currentPdfPage: null,
    },
    getNextMessages: (messages) =>
      buildValidatedChatRerunMessages({
        assistantMessageId: "a1",
        messages,
      }),
    lastSentPdfContextByThread,
    messages: [human, assistant],
    request: async (nextContext) => {
      requestContext = nextContext;
      return emptyStream;
    },
    runStreamingRequest: (start) => {
      void start(new AbortController().signal);
    },
    setMessages: () => undefined,
    threadId: "thread-1",
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(requestContext?.currentPdfName, "New.pdf");
  assert.equal(requestContext?.currentPdfDocumentId, "doc-2");
  assert.deepEqual(lastSentPdfContextByThread.get("thread-1"), {
    currentPdfDocumentId: "doc-2",
    currentPdfName: "New.pdf",
    currentPdfPage: null,
  });
});
