import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { ComponentProps } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  AssistantRuntimeProvider,
  ThreadPrimitive,
  useLocalRuntime,
  type ChatModelAdapter,
} from "@assistant-ui/react";
import { Chat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";

import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import type { AssistantChatMessage, PdfChatMessage } from "@/lib/chat/types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import {
  AssistantMessage,
  AssistantMessageContent,
  AssistantMessageLoading,
} from "./ai";

ensureCssModuleHooks();

const inertChatModel = {
  async run() {
    return { content: [] };
  },
} satisfies ChatModelAdapter;

function RunningAssistantMessageHarness({
  message,
}: {
  message: AssistantChatMessage;
}) {
  const runtime = useLocalRuntime(inertChatModel, {
    initialMessages: [
      {
        content: "Partial answer",
        id: message.id,
        role: "assistant",
      },
    ],
  });
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <PdfViewerHighlightContext.Provider
        value={{
          clearTransientHighlightOwner: () => true,
          highlightBackendDocumentRegions: async () => true,
          reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
        }}
      >
        <ThreadPrimitive.Root>
          <ThreadPrimitive.Messages>
            {({ message: runtimeMessage }) =>
              runtimeMessage.role === "assistant" ? (
                <AssistantMessage
                  isLoading
                  message={message}
                  messageId={message.id}
                />
              ) : null
            }
          </ThreadPrimitive.Messages>
        </ThreadPrimitive.Root>
      </PdfViewerHighlightContext.Provider>
    </AssistantRuntimeProvider>
  );
}

test("assistant loading indicator renders a staggered, reduced-motion-safe wave", () => {
  const view = render(<AssistantMessageLoading />);
  const status = view.getByRole("status", {
    name: "Assistant is responding",
  });
  const dots = [...status.querySelectorAll("span")];

  assert.equal(status.textContent, "");
  assert.equal(dots.length, 3);
  assert.deepEqual(
    dots.map((dot) => (dot as HTMLElement).style.animationDelay),
    ["-270ms", "-135ms", "0ms"],
  );
  for (const dot of dots) {
    assert.ok(dot.classList.contains("assistant-thinking-dot"));
    assert.ok(dot.classList.contains("size-1.5"));
  }
});

test("running assistant messages leave the unfinished indicator to the thread renderer", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-running",
    parts: [{ type: "text", text: "Partial answer" }],
    role: "assistant",
  };
  const view = render(<RunningAssistantMessageHarness message={message} />);

  assert.ok(await view.findByText("Partial answer"));
  assert.equal(
    view.queryByRole("status", { name: "Assistant is responding" }),
    null,
  );
});

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((promiseResolve) => {
    resolve = promiseResolve;
  });
  return { promise, resolve };
}

type AssistantMessageTestProps = ComponentProps<typeof AssistantMessageContent>;
type HighlightContextValue = ComponentProps<
  typeof PdfViewerHighlightContext.Provider
>["value"];

function renderAssistantMessages(
  highlightContext: HighlightContextValue,
  messages: AssistantMessageTestProps[],
) {
  return render(assistantMessagesElement(highlightContext, messages));
}

function assistantMessagesElement(
  highlightContext: HighlightContextValue,
  messages: AssistantMessageTestProps[],
) {
  return (
    <PdfViewerHighlightContext.Provider value={highlightContext}>
      {messages.map((message, index) => (
        <AssistantMessageContent
          key={`${message.message.id}-${index}`}
          {...message}
        />
      ))}
    </PdfViewerHighlightContext.Provider>
  );
}

test("compact tool parts expose state without raw input or output", () => {
  const message: AssistantChatMessage = {
    id: "assistant-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "output-available",
        input: { summary: "Listed project documents" },
        output: null,
        title: "Listing documents",
      },
      {
        type: "tool-retrieve_project_context",
        toolCallId: "retrieve-1",
        state: "input-available",
        input: { summary: "Searching the project" },
        title: "Retrieving context",
      },
      {
        type: "tool-statement_search",
        toolCallId: "statement-1",
        state: "output-error",
        input: undefined,
        errorText: "Statement search failed.",
        title: "Searching statements",
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ isLoading: true, message }],
  );

  assert.match(view.container.textContent ?? "", /Listing documents/);
  assert.ok(
    view.getByRole("status", { name: "Listing documents: Completed" }),
  );
  assert.ok(
    view.getByRole("status", { name: "Retrieving context: In progress" }),
  );
  assert.ok(
    view.getByRole("status", { name: "Searching statements: Failed" }),
  );
  assert.match(view.container.textContent ?? "", /Searching the project/);
  assert.match(view.container.textContent ?? "", /Statement search failed\./);
  assert.doesNotMatch(view.container.textContent ?? "", /Topology Notes/);
  assert.equal(view.container.querySelector("button"), null);
});

test("valid-JSON malformed source parts survive the wire parser and render safe text", async () => {
  const stream = [
    'data: {"type":"start","messageId":"assistant-malformed"}',
    'data: {"type":"text-start","id":"text-malformed"}',
    'data: {"type":"text-delta","id":"text-malformed","delta":"Safe answer"}',
    'data: {"type":"text-end","id":"text-malformed"}',
    'data: {"type":"data-rag-sources","id":"sources-malformed","data":{"toolCallId":7,"sources":[{"sourceId":false,"documentId":3}]}}',
    'data: {"type":"finish","finishReason":"stop"}',
    "data: [DONE]",
    "",
  ].join("\n\n");
  const chat = new Chat<PdfChatMessage>({
    id: "thread-malformed",
    transport: new DefaultChatTransport<PdfChatMessage>({
      api: "/unused",
      fetch: async () =>
        new Response(stream, {
          headers: {
            "content-type": "text/event-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
    }),
  });

  await chat.sendMessage({
    id: "human-malformed",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });
  const parsedAssistant = chat.messages.at(-1);
  assert.ok(parsedAssistant?.role === "assistant");
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message: parsedAssistant }],
  );

  assert.ok(await view.findByText("Safe answer"));
  assert.equal(view.queryByRole("button", { name: /source/i }), null);
});

test("running prefixes keep explicit sources live and defer full citation annotation until settlement", async () => {
  const chunkTarget = chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    sourceRef: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk source",
  });
  const highlightContext: HighlightContextValue = {
    clearTransientHighlightOwner: () => true,
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const messageAt = (text: string, settled: boolean): AssistantChatMessage => {
    const message = messageWithRagSources(text, [chunkTarget]);
    const mentionStart = text.indexOf("Theorem 4.5");
    return {
      ...message,
      metadata: {
        citation_context: { current_pdf_document_id: "doc-1" },
      },
      parts:
        settled && mentionStart >= 0
          ? [
              ...message.parts,
              {
                type: "data-statement-mention-annotations",
                data: {
                  occurrences: [
                    {
                      text_part_index: 1,
                      start_utf16: mentionStart,
                      end_utf16: mentionStart + "Theorem 4.5".length,
                      overlap_group: null,
                      statement_index: 4,
                      statement_name: "Theorem 4.5",
                    },
                  ],
                },
              },
            ]
          : message.parts,
    };
  };
  const propsAt = (
    text: string,
    isLoading: boolean,
  ): AssistantMessageTestProps => ({
    isLoading,
    message: messageAt(text, !isLoading),
  });
  const view = render(
    assistantMessagesElement(highlightContext, [propsAt("Use Theorem", true)]),
  );

  for (const prefix of [
    "Use Theorem 4.5",
    "Use Theorem 4.5 with [source:chunk_001].",
  ]) {
    view.rerender(
      assistantMessagesElement(highlightContext, [propsAt(prefix, true)]),
    );
    await waitFor(() => {
      assert.equal((view.container.textContent ?? "").includes(prefix), true);
    });
    assert.equal(view.queryByTitle("Theorem 4.5"), null);
  }

  assert.ok(await view.findByTitle("Chunk source"));
  assert.match(view.container.textContent ?? "", /\[source:chunk_001\]/);

  view.rerender(
    assistantMessagesElement(highlightContext, [
      propsAt("Use Theorem 4.5 with [source:chunk_001].", false),
    ]),
  );

  assert.ok(await view.findByTitle("Theorem 4.5"));
  assert.ok(await view.findByTitle("Chunk source"));
  await waitFor(() => {
    assert.doesNotMatch(
      view.container.textContent ?? "",
      /\[source:chunk_001\]/,
    );
  });
});

test("older citation hydration cannot focus after a newer click", async () => {
  const citationA = chunkCitationTarget({
    documentId: "document-a",
    documentTitle: "Document A",
    chunkId: "chunk-a",
    pageIndices: [0],
    snippet: "Citation A",
  });
  const citationB = chunkCitationTarget({
    documentId: "document-b",
    documentTitle: "Document B",
    chunkId: "chunk-b",
    pageIndices: [1],
    snippet: "Citation B",
  });
  const message = messageWithRagSources(
    "Compare [source:chunk-a] with [source:chunk-b].",
    [citationA, citationB],
  );
  const hydratedA = deferred<CitationTarget>();
  const highlightCalls: string[] = [];
  let focusRevision = 0;
  const user = userEvent.setup();
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      highlightBackendDocumentRegions: async (documentId) => {
        highlightCalls.push(documentId);
        return true;
      },
      reserveDocumentHighlightFocus: () => {
        const reservationRevision = ++focusRevision;
        return {
          isCurrent: () => reservationRevision === focusRevision,
        };
      },
    },
    [
      {
        message,
        hydrateCitationTarget: async (target) =>
          target.id === citationA.id ? await hydratedA.promise : target,
      },
    ],
  );
  const buttonA = await view.findByTitle("Citation A");

  await user.click(buttonA);
  const buttonB = await view.findByTitle("Citation B");
  await user.click(buttonB);
  await waitFor(() => {
    assert.deepEqual(highlightCalls, ["document-b"]);
  });

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
  assert.equal(
    (await view.findByTitle("Citation A")).className.includes("bg-amber-500"),
    false,
  );
  assert.equal(
    (await view.findByTitle("Citation B")).className.includes("bg-amber-500"),
    true,
  );
});

test("citation intent is shared across distinct assistant messages", async () => {
  const citationA = chunkCitationTarget({
    documentId: "document-a",
    documentTitle: "Document A",
    chunkId: "chunk-a",
    pageIndices: [0],
    snippet: "Citation A",
  });
  const citationB = chunkCitationTarget({
    documentId: "document-b",
    documentTitle: "Document B",
    chunkId: "chunk-b",
    pageIndices: [1],
    snippet: "Citation B",
  });
  const hydratedA = deferred<CitationTarget>();
  const highlightCalls: string[] = [];
  let focusRevision = 0;
  const user = userEvent.setup();
  const contextValue = {
    clearTransientHighlightOwner: () => true,
    highlightBackendDocumentRegions: async (
      documentId: string,
      _regions: CitationTarget["regions"],
      options?: { focusReservation?: { isCurrent: () => boolean } },
    ) => {
      if (!options?.focusReservation?.isCurrent()) return false;
      highlightCalls.push(documentId);
      return true;
    },
    reserveDocumentHighlightFocus: () => {
      const reservationRevision = ++focusRevision;
      return { isCurrent: () => reservationRevision === focusRevision };
    },
  };
  const messageA = messageWithRagSources("First [source:chunk-a].", [
    citationA,
  ]);
  const messageB = messageWithRagSources("Second [source:chunk-b].", [
    citationB,
  ]);
  const view = renderAssistantMessages(contextValue, [
    {
      message: messageA,
      hydrateCitationTarget: async () => await hydratedA.promise,
    },
    {
      message: messageB,
      hydrateCitationTarget: async (target) => target,
    },
  ]);

  await user.click(await view.findByTitle("Citation A"));
  await user.click(await view.findByTitle("Citation B"));
  await waitFor(() => assert.deepEqual(highlightCalls, ["document-b"]));

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
});

test("a citation hydration failure can be retried by clicking the same consumer", async () => {
  const target = chunkCitationTarget({
    documentId: "document-retry",
    documentTitle: "Retry Document",
    chunkId: "chunk-retry",
    pageIndices: [2],
    snippet: "Retry citation",
  });
  let hydrationAttempts = 0;
  const highlightedDocuments: string[] = [];
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      highlightBackendDocumentRegions: async (documentId) => {
        highlightedDocuments.push(documentId);
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [
      {
        hydrateCitationTarget: async (candidate) => {
          hydrationAttempts += 1;
          if (hydrationAttempts === 1) {
            throw new Error("Citation detail is temporarily unavailable.");
          }
          return candidate;
        },
        message: messageWithRagSources("Use [source:chunk-retry].", [target]),
      },
    ],
  );
  const user = userEvent.setup();

  await user.click(await view.findByTitle("Retry citation"));
  await waitFor(() => assert.equal(hydrationAttempts, 1));
  assert.deepEqual(highlightedDocuments, []);

  await user.click(await view.findByTitle("Retry citation"));
  await waitFor(() => assert.equal(hydrationAttempts, 2));
  await waitFor(() =>
    assert.deepEqual(highlightedDocuments, ["document-retry"]),
  );
});
