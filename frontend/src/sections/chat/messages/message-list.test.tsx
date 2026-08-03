import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { afterEach } from "node:test";
import {
  AssistantRuntimeProvider,
  useExternalStoreRuntime,
  type ThreadMessageLike,
} from "@assistant-ui/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, waitFor, within } from "@testing-library/react";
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
import { MessageList, runThreadActionIfIdle } from "./message-list";

ensureCssModuleHooks();
afterEach(cleanup);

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

function assertSingleRespondingStatus(container: HTMLElement): void {
  const statuses = within(container).getAllByRole("status", {
    name: "Assistant is responding",
  });
  assert.equal(statuses.length, 1);
  assert.equal(
    statuses[0]!.querySelectorAll(".assistant-thinking-dot").length,
    3,
  );
}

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
  assertSingleRespondingStatus(view.container);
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

test("completed reasoning toggles without mutating or reordering message parts", async () => {
  const message: PdfChatMessage = {
    id: "assistant-completed-reasoning",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Plan first", state: "done" },
      { type: "step-start" },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-completed",
        state: "output-available",
        input: { summary: "All project documents" },
        output: null,
        title: "Listing documents",
      },
      { type: "reasoning", text: "Check result", state: "done" },
      { type: "text", text: "Final answer", state: "done" },
    ],
  };
  const originalParts = message.parts;
  const originalValue = structuredClone(message.parts);
  const messages = [message];
  const hiddenProps = {
    initialMessages: messages,
    reloads: [] as Array<string | null>,
    showReasoning: false,
  };
  const view = render(<RuntimeHarness {...hiddenProps} />);

  assert.equal(view.queryByText("Plan first"), null);
  assert.equal(view.queryByText("Check result"), null);
  assert.ok(await view.findByText("Final answer"));

  view.rerender(<RuntimeHarness {...hiddenProps} showReasoning />);
  assert.ok(await view.findByText("Plan first"));
  assert.ok(await view.findByText("Check result"));
  const rendered = view.container.textContent ?? "";
  assert.ok(
    rendered.indexOf("Plan first") < rendered.indexOf("Listing documents"),
  );
  assert.ok(
    rendered.indexOf("Listing documents") < rendered.indexOf("Check result"),
  );
  assert.ok(
    rendered.indexOf("Check result") < rendered.indexOf("Final answer"),
  );
  assert.equal(message.parts, originalParts);
  assert.deepEqual(message.parts, originalValue);

  view.rerender(<RuntimeHarness {...hiddenProps} />);
  assert.equal(view.queryByText("Plan first"), null);
  assert.equal(view.queryByText("Check result"), null);
  assert.equal(message.parts, originalParts);
  assert.deepEqual(message.parts, originalValue);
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

  const emptyMessage: PdfChatMessage = {
    id: "assistant-empty",
    parts: [],
    role: "assistant",
  };
  const empty = render(
    <RuntimeHarness
      initialMessages={[emptyMessage]}
      initialRunning
      reloads={[]}
    />,
  );
  assert.equal(
    empty.queryByRole("button", { name: "Fork conversation" }),
    null,
  );
  assertSingleRespondingStatus(empty.container);
  empty.unmount();

  const settled = render(
    <RuntimeHarness initialMessages={[emptyMessage]} reloads={[]} />,
  );
  assert.ok(settled.getByRole("button", { name: "Fork conversation" }));
  assert.ok(settled.getByRole("button", { name: "Regenerate response" }));
  assert.equal(settled.queryByRole("button", { name: "Copy content" }), null);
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
  assertSingleRespondingStatus(view.container);
  assert.ok(view.container.querySelector(".assistant-message-body"));
  assert.equal(
    view.container.querySelector(".assistant-message-actions"),
    null,
  );
  assert.equal(view.queryByRole("button", { name: "Copy content" }), null);

  view.unmount();

  const settled = render(
    <RuntimeHarness
      initialMessages={[
        assistantMessage("assistant-streaming", "Streamed answer"),
      ]}
      reloads={[]}
    />,
  );
  assert.ok(settled.getByRole("button", { name: "Copy content" }));
  assert.ok(settled.container.querySelector(".assistant-message-actions"));
  assert.ok(settled.getByRole("button", { name: "Fork conversation" }));
  assert.ok(settled.getByRole("button", { name: "Regenerate response" }));
});

test("valid assistant updates stay on the normal render path", async () => {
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
  assert.equal(view.queryByRole("button", { name: "Retry" }), null);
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

test("malformed assistant fallback rejects non-user parents and hides running retries", async () => {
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
  assert.equal(
    within(running.container).queryByRole("button", { name: "Retry" }),
    null,
  );
  assertSingleRespondingStatus(running.container);
  assert.deepEqual(reloads, []);
  assert.ok(controls.current);
  const runningControls = controls.current;

  await act(async () => runningControls.updateRunning(false));
  await userEvent
    .setup()
    .click(
      await within(running.container).findByRole("button", { name: "Retry" }),
    );
  await waitFor(() => assert.deepEqual(reloads, ["running-user"]));
});

test("thread action admission rechecks the live running state", () => {
  let calls = 0;
  const action = () => {
    calls += 1;
  };

  runThreadActionIfIdle({ getState: () => ({ isRunning: true }) }, action);
  assert.equal(calls, 0);

  runThreadActionIfIdle({ getState: () => ({ isRunning: false }) }, action);
  assert.equal(calls, 1);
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
