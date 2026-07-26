import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  AssistantRuntimeProvider,
  useExternalStoreRuntime,
  type ThreadMessageLike,
} from "@assistant-ui/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useLayoutEffect, useState } from "react";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { canonicalAssistantRetryTarget } from "./assistant-action-admission";
import { MessageList } from "./message-list";

ensureCssModuleHooks();

const userMessage = (id: string, text = "Question"): PdfChatMessage => ({
  id,
  parts: [{ type: "text", text }],
  role: "user",
});

const assistantMessage = (id: string, text = "Answer"): PdfChatMessage => ({
  id,
  parts: [{ type: "text", text }],
  role: "assistant",
});

type RuntimeHarnessControls = Readonly<{
  updateMessages: (messages: PdfChatMessage[]) => void;
  updateRunning: (isRunning: boolean) => void;
}>;

function RuntimeHarness({
  initialMessages,
  initialRunning = false,
  hideToolCalls = false,
  onControls,
  reloads,
  showReasoning = true,
}: {
  initialMessages: PdfChatMessage[];
  initialRunning?: boolean;
  hideToolCalls?: boolean;
  onControls?: (controls: RuntimeHarnessControls) => void;
  reloads: Array<string | null>;
  showReasoning?: boolean;
}) {
  const [messages, setMessages] = useState(initialMessages);
  const [isRunning, setIsRunning] = useState(initialRunning);
  const [queryClient] = useState(
    () => new QueryClient({ defaultOptions: { queries: { retry: false } } }),
  );
  useLayoutEffect(() => {
    onControls?.({
      updateMessages: setMessages,
      updateRunning: setIsRunning,
    });
  }, [onControls]);
  const runtime = useExternalStoreRuntime({
    convertMessage(message: PdfChatMessage): ThreadMessageLike {
      const malformedAssistant = message.id.startsWith("malformed-");
      return {
        content: message.parts
          .filter((part) => part.type === "text")
          .map((part) => ({ type: "text" as const, text: part.text })),
        id: message.id,
        role: malformedAssistant ? "assistant" : message.role,
        ...(malformedAssistant
          ? {
              status: {
                type: "incomplete" as const,
                reason: "error" as const,
                error: "Malformed assistant payload",
              },
            }
          : {}),
      };
    },
    isRunning,
    messages,
    onNew: async () => undefined,
    onReload: async (parentId) => {
      reloads.push(parentId);
    },
  });

  return (
    <QueryClientProvider client={queryClient}>
      <AssistantRuntimeProvider runtime={runtime}>
        <PdfViewerHighlightContext.Provider
          value={{
            clearTransientHighlightOwner: () => true,
            highlightBackendDocumentRegions: async () => true,
            reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
          }}
        >
          <MessageList
            assistantRendering={{
              apiUrl: "http://api.test",
              hideToolCalls,
              showReasoning,
            }}
            chatStarted
            createEditRunContext={() => null}
            footer={null}
            onFork={() => undefined}
            projectDocuments={[]}
          />
        </PdfViewerHighlightContext.Provider>
      </AssistantRuntimeProvider>
    </QueryClientProvider>
  );
}

test("running tool-only assistant output remains visible without actions", async () => {
  const message: PdfChatMessage = {
    id: "assistant-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "input-available",
        input: {},
        title: "Listing documents",
      },
    ],
  };
  const view = render(
    <RuntimeHarness initialMessages={[message]} initialRunning reloads={[]} />,
  );

  assert.ok(await view.findByText("Listing documents"));
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);
  assert.equal(view.queryByRole("button", { name: "Copy content" }), null);
});

test("running typed source-only assistant output remains visible", async () => {
  const source = chunkCitationTarget({
    chunkId: "chunk-1",
    documentId: "doc-1",
    documentTitle: "Notes",
    pageIndices: [0],
    snippet: "Live source",
  });
  const message = messageWithRagSources("", [source]);
  const view = render(
    <RuntimeHarness initialMessages={[message]} initialRunning reloads={[]} />,
  );

  assert.ok(await view.findByTitle("Live source"));
});

test("running reasoning-only output respects visibility settings", async () => {
  const message: PdfChatMessage = {
    id: "assistant-reasoning",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Checking the source", state: "streaming" },
    ],
  };
  const visible = render(
    <RuntimeHarness initialMessages={[message]} initialRunning reloads={[]} />,
  );

  assert.ok(await visible.findByText("Checking the source"));
  visible.unmount();

  const hidden = render(
    <RuntimeHarness
      initialMessages={[message]}
      initialRunning
      reloads={[]}
      showReasoning={false}
    />,
  );
  assert.equal(hidden.queryByText("Checking the source"), null);
});

test("hidden tools and a genuinely empty running assistant stay placeholders", async () => {
  const hiddenTool: PdfChatMessage = {
    id: "assistant-hidden-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-hidden",
        state: "input-available",
        input: {},
        title: "Hidden listing",
      },
    ],
  };
  const view = render(
    <RuntimeHarness
      hideToolCalls
      initialMessages={[hiddenTool]}
      initialRunning
      reloads={[]}
    />,
  );
  assert.equal(view.queryByText("Hidden listing"), null);
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);
  view.unmount();

  const controls = { current: null as RuntimeHarnessControls | null };
  const empty = render(
    <RuntimeHarness
      initialMessages={[
        { id: "assistant-empty", parts: [], role: "assistant" },
      ]}
      initialRunning
      onControls={(nextControls) => {
        controls.current = nextControls;
      }}
      reloads={[]}
    />,
  );
  assert.equal(
    empty.queryByRole("button", { name: "Fork conversation" }),
    null,
  );
  assert.ok(controls.current);
  await act(async () => controls.current?.updateRunning(false));
  assert.ok(await empty.findByRole("button", { name: "Fork conversation" }));
  assert.ok(empty.getByRole("button", { name: "Regenerate response" }));
  assert.equal(empty.queryByRole("button", { name: "Copy content" }), null);
});

test("streamed text becomes actionable only after runtime settlement", async () => {
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = render(
    <RuntimeHarness
      initialMessages={[
        { id: "assistant-streaming", parts: [], role: "assistant" },
      ]}
      initialRunning
      onControls={(nextControls) => {
        controls.current = nextControls;
      }}
      reloads={[]}
    />,
  );
  assert.equal(view.queryByText("Streamed answer"), null);
  assert.ok(controls.current);
  const runtimeControls = controls.current;

  await act(async () => {
    runtimeControls.updateMessages([
      assistantMessage("assistant-streaming", "Streamed answer"),
    ]);
  });
  assert.ok(await view.findByText("Streamed answer"));
  assert.equal(view.queryByRole("button", { name: "Copy content" }), null);

  await act(async () => runtimeControls.updateRunning(false));
  assert.ok(await view.findByRole("button", { name: "Copy content" }));
  assert.ok(view.getByRole("button", { name: "Fork conversation" }));
  assert.ok(view.getByRole("button", { name: "Regenerate response" }));
});

test("valid assistant render and update never execute the fallback retry scan", async (t) => {
  const originalFind = Array.prototype.find;
  let retryScanCalls = 0;
  Array.prototype.find = function find<T>(
    this: T[],
    predicate: (value: T, index: number, obj: T[]) => unknown,
    thisArg?: unknown,
  ) {
    if (new Error().stack?.includes("canonicalAssistantRetryTarget")) {
      retryScanCalls += 1;
    }
    return originalFind.call(this, predicate, thisArg);
  } as typeof Array.prototype.find;
  t.after(() => {
    Array.prototype.find = originalFind;
  });
  const reloads: Array<string | null> = [];
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = render(
    <RuntimeHarness
      initialMessages={[
        userMessage("valid-user"),
        assistantMessage("valid-assistant"),
      ]}
      onControls={(nextControls) => {
        controls.current = nextControls;
      }}
      reloads={reloads}
    />,
  );
  await view.findByText("Answer");
  assert.ok(controls.current);
  const mountedControls = controls.current;

  await act(async () => {
    mountedControls.updateMessages([
      userMessage("valid-user"),
      assistantMessage("valid-assistant", "Updated answer"),
    ]);
  });

  await view.findByText("Updated answer");
  assert.equal(retryScanCalls, 0);
});

test("malformed assistant fallback retries only its canonical user parent while idle", async () => {
  const reloads: Array<string | null> = [];
  const view = render(
    <RuntimeHarness
      initialMessages={[
        userMessage("retry-user"),
        userMessage("malformed-assistant"),
      ]}
      reloads={reloads}
    />,
  );

  await userEvent
    .setup()
    .click(await view.findByRole("button", { name: "Retry" }));
  await waitFor(() => assert.deepEqual(reloads, ["retry-user"]));
});

test("malformed assistant fallback rejects non-user parents and running retries", async () => {
  const reloads: Array<string | null> = [];
  const controls = { current: null as RuntimeHarnessControls | null };
  const assistantParent = render(
    <RuntimeHarness
      initialMessages={[
        assistantMessage("assistant-parent"),
        userMessage("malformed-assistant"),
      ]}
      reloads={reloads}
    />,
  );
  assert.equal(
    await assistantParent.findByText("Malformed assistant payload"),
    assistantParent.getByText("Malformed assistant payload"),
  );
  assert.equal(assistantParent.queryByRole("button", { name: "Retry" }), null);
  assistantParent.unmount();

  const running = render(
    <RuntimeHarness
      initialMessages={[
        userMessage("running-user"),
        userMessage("malformed-running-assistant"),
      ]}
      initialRunning
      onControls={(nextControls) => {
        controls.current = nextControls;
      }}
      reloads={reloads}
    />,
  );
  await userEvent
    .setup()
    .click(await running.findByRole("button", { name: "Retry" }));
  assert.deepEqual(reloads, []);
  assert.ok(controls.current);
  const runningControls = controls.current;

  await act(async () => runningControls.updateRunning(false));
  await userEvent
    .setup()
    .click(await running.findByRole("button", { name: "Retry" }));
  await waitFor(() => assert.deepEqual(reloads, ["running-user"]));
});

test("retry target admission rejects blank, missing, and assistant parents", () => {
  const messages = [
    { id: "user-parent", role: "user" },
    { id: "assistant-parent", role: "assistant" },
  ];
  assert.equal(canonicalAssistantRetryTarget("", messages), null);
  assert.equal(canonicalAssistantRetryTarget("   ", messages), null);
  assert.equal(canonicalAssistantRetryTarget("missing", messages), null);
  assert.equal(
    canonicalAssistantRetryTarget("assistant-parent", messages),
    null,
  );
  assert.equal(
    canonicalAssistantRetryTarget("user-parent", messages),
    "user-parent",
  );
});
