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
}

function RuntimeHarness({
  initialMessages,
  initialRunning = false,
  onControls,
  reloads,
}: {
  initialMessages: PdfChatMessage[];
  initialRunning?: boolean;
  onControls?: (controls: RuntimeHarnessControls) => void;
  reloads: Array<string | null>;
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

test("running reasoning is nested and hidden until its thought is expanded", async () => {
  const message: PdfChatMessage = {
    id: "assistant-reasoning",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Checking the source", state: "streaming" },
    ],
  };
  const view = render(
    <RuntimeHarness initialMessages={[message]} initialRunning reloads={[]} />,
  );
  const user = userEvent.setup();

  const workingSummary = await view.findByText("Working…");
  const activity = workingSummary.closest("details");
  assert.ok(activity instanceof HTMLElement);
  assert.equal(activity.tagName, "DETAILS");
  assert.equal((activity as HTMLDetailsElement).open, true);
  assert.equal(view.queryByText("Checking the source"), null);
  await user.click(view.getByText("Thinking"));
  assert.ok(await view.findByText("Checking the source"));
});

test("completed activity is collapsed with independently expandable thoughts", async () => {
  const message: PdfChatMessage = {
    id: "assistant-completed-reasoning",
    metadata: { duration_seconds: 83 },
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
  const view = render(
    <RuntimeHarness initialMessages={[message]} reloads={[]} />,
  );
  const user = userEvent.setup();

  assert.equal(view.queryByText("Plan first"), null);
  assert.equal(view.queryByText("Check result"), null);
  assert.ok(await view.findByText("Final answer"));
  const workedSummary = view.getByText("Worked for 1 minute 23 seconds");
  const activity = workedSummary.closest("details");
  assert.ok(activity instanceof HTMLElement);
  assert.equal(activity.tagName, "DETAILS");
  assert.equal((activity as HTMLDetailsElement).open, false);

  await user.click(workedSummary);
  assert.equal((activity as HTMLDetailsElement).open, true);
  const thoughtSummaries = view.getAllByText("Thought");
  assert.equal(thoughtSummaries.length, 2);
  await user.click(thoughtSummaries[0]!);
  await user.click(thoughtSummaries[1]!);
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
});

test("running tools are shown while a genuinely empty response stays a placeholder", async () => {
  const runningTool: PdfChatMessage = {
    id: "assistant-running-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-hidden",
        state: "input-available",
        input: {},
        title: "Visible listing",
      },
    ],
  };
  const view = render(
    <RuntimeHarness
      initialMessages={[runningTool]}
      initialRunning
      reloads={[]}
    />,
  );
  assert.ok(await view.findByText("Visible listing"));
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
