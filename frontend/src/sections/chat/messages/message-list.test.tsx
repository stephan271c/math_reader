import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { afterEach, type TestContext } from "node:test";
import {
  AssistantRuntimeProvider,
  useAuiState,
  useExternalStoreRuntime,
  type ThreadMessageLike,
} from "@assistant-ui/react";
import { act, cleanup, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useLayoutEffect, useState } from "react";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  projectA,
  renderRuntimeHarness,
  threadA,
} from "@/sections/chat/runtime/chat-runtime-test-support";
import {
  useMathReaderChatRuntime,
  useMathReaderChatThreadPresentation,
} from "@/sections/chat/runtime/chat-runtime-provider";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { MessageList } from "./message-list";
import { runThreadActionIfIdle } from "./thread-actions";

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

type RuntimeHarnessProps = Readonly<{
  initialMessages: PdfChatMessage[];
  initialRunning?: boolean;
  onControls?: (controls: RuntimeHarnessControls) => void;
  reloads: Array<string | null>;
  forks?: string[];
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
  forks,
}: RuntimeHarnessProps) {
  const selectedLocalThreadId = useAuiState((state) => state.threadListItem.id);
  const selectedThreadPresentation = useMathReaderChatThreadPresentation(
    selectedLocalThreadId,
  );
  const { presentationStore } = useMathReaderChatRuntime();
  const [messages, setMessages] = useState(initialMessages);
  const [isRunning, setIsRunning] = useState(initialRunning);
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
  const nestedLocalThreadId = runtime.threads.mainItem.getState().id;
  useLayoutEffect(() => {
    if (nestedLocalThreadId === selectedLocalThreadId) return;
    // MessageList reads model selection through the production chat provider,
    // so the nested external-store runtime must observe that same selection.
    presentationStore.set(nestedLocalThreadId, selectedThreadPresentation);
    return () => {
      presentationStore.delete(nestedLocalThreadId);
    };
  }, [
    nestedLocalThreadId,
    presentationStore,
    selectedLocalThreadId,
    selectedThreadPresentation,
  ]);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <PdfViewerHighlightContext.Provider
        value={{
          clearTransientHighlightOwner: () => true,
          navigateBackendDocumentRegions: async () => ({
            status: "applied" as const,
            viewerDocumentId: "viewer-test",
          }),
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
          onFork={(messageId) => forks?.push(messageId)}
          projectDocuments={[]}
        />
      </PdfViewerHighlightContext.Provider>
    </AssistantRuntimeProvider>
  );
}

function renderMessageList(t: TestContext, props: RuntimeHarnessProps) {
  const harness = renderRuntimeHarness(t, {
    initialProjectId: projectA,
    initialThreadId: threadA,
    runtimeChildren: <RuntimeHarness {...props} />,
  });
  return Object.assign(within(harness.container), {
    container: harness.container,
  });
}

test("running tool-only assistant output shows activity and responding status", async (t) => {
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
  const view = renderMessageList(t, {
    initialMessages: [message],
    initialRunning: true,
    reloads: [],
  });

  assert.ok(await view.findByText("Listing documents"));
  assertSingleRespondingStatus(view.container);
});

test("running typed source-only assistant output remains visible", async (t) => {
  const source = chunkCitationTarget({
    chunkId: "chunk-1",
    documentId: "doc-1",
    documentTitle: "Notes",
    pageIndices: [0],
    snippet: "Live source",
  });
  const message = messageWithRagSources("", [source]);
  const view = renderMessageList(t, {
    initialMessages: [message],
    initialRunning: true,
    reloads: [],
  });

  const marker = await view.findByRole("button", { name: "[chunk-1]" });
  assert.equal(marker.getAttribute("title"), null);
});

test("running reasoning is nested and hidden until its thought is expanded", async (t) => {
  const message: PdfChatMessage = {
    id: "assistant-reasoning",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Checking the source", state: "streaming" },
    ],
  };
  const view = renderMessageList(t, {
    initialMessages: [message],
    initialRunning: true,
    reloads: [],
  });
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

test("completed activity is collapsed with independently expandable thoughts", async (t) => {
  const message: PdfChatMessage = {
    id: "assistant-completed-reasoning",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Plan first", state: "done" },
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
  const view = renderMessageList(t, {
    initialMessages: [message],
    reloads: [],
  });
  const user = userEvent.setup();

  assert.equal(view.queryByText("Plan first"), null);
  assert.equal(view.queryByText("Check result"), null);
  assert.ok(await view.findByText("Final answer"));
  const workedSummary = view.getByText("Work details");
  const activity = workedSummary.closest("details");
  assert.ok(activity instanceof HTMLElement);
  assert.equal(activity.tagName, "DETAILS");
  assert.equal((activity as HTMLDetailsElement).open, false);

  await user.click(workedSummary);
  assert.equal((activity as HTMLDetailsElement).open, true);
  const thoughtSummaries = view.getAllByText("Thought details");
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

test("successful compaction is marked before the affected assistant response", async (t) => {
  const compacted = assistantMessage("assistant-compacted", "Shortened answer");
  compacted.metadata = {
    context_snapshot: {
      accounting_provenance: "authoritative",
      breakdown: {
        input_tokens: 20_000,
        reasoning_tokens: 2_000,
        tool_call_tokens: 3_000,
        output_tokens: 5_000,
      },
      breakdown_provenance: "estimated",
      cached_input_tokens: null,
      canonical_revision: 4,
      compaction_threshold_source: "default",
      context_limit_tokens: 258_000,
      effective_compaction_threshold_tokens: 232_000,
      last_compaction: {
        after_tokens: 30_000,
        before_tokens: 240_000,
        updated_at: "2026-08-29T13:00:00Z",
      },
      provider_slug: "openai",
      remaining_tokens: 228_000,
      remote_model_id: "gpt-context",
      status: "available",
      thread_id: "11111111-1111-4111-8111-111111111111",
      updated_at: "2026-08-29T13:00:01Z",
      used_tokens: 30_000,
    },
  };
  const view = renderMessageList(t, {
    initialMessages: [
      userMessage("user-before-compaction"),
      compacted,
      userMessage("user-after-compaction", "Follow-up"),
      assistantMessage("assistant-after-compaction", "Later answer"),
    ],
    reloads: [],
  });

  const marker = await view.findByText("Context automatically compacted");
  assert.equal(
    marker.parentElement?.getAttribute("title"),
    "240,000 tokens before, 30,000 after",
  );
  assert.ok(
    (view.container.textContent ?? "").indexOf(marker.textContent ?? "") <
      (view.container.textContent ?? "").indexOf("Shortened answer"),
  );
  assert.equal(view.getAllByText("Context automatically compacted").length, 1);
});

test("empty output exposes only non-copy actions after settlement", async (t) => {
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
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = renderMessageList(t, {
    initialMessages: [runningTool],
    initialRunning: true,
    onControls: (nextControls) => {
      controls.current = nextControls;
    },
    reloads: [],
  });
  assert.ok(await view.findByText("Visible listing"));
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);

  const emptyMessage: PdfChatMessage = {
    id: "assistant-empty",
    parts: [],
    role: "assistant",
  };
  assert.ok(controls.current);
  const runtimeControls = controls.current;
  await act(async () => {
    runtimeControls.updateMessages([emptyMessage]);
  });
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);
  assertSingleRespondingStatus(view.container);

  await act(async () => {
    runtimeControls.updateRunning(false);
  });
  await waitFor(() => {
    assert.ok(view.getByRole("button", { name: "Fork conversation" }));
    assert.ok(view.getByRole("button", { name: "Regenerate response" }));
    assert.equal(view.queryByRole("button", { name: "Copy content" }), null);
  });
});

test("streamed text becomes actionable only after runtime settlement", async (t) => {
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = renderMessageList(t, {
    initialMessages: [
      { id: "assistant-streaming", parts: [], role: "assistant" },
    ],
    initialRunning: true,
    onControls: (nextControls) => {
      controls.current = nextControls;
    },
    reloads: [],
  });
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

  await act(async () => {
    runtimeControls.updateRunning(false);
  });
  await waitFor(() => {
    assert.ok(view.container.querySelector(".assistant-message-actions"));
    assert.ok(view.getByRole("button", { name: "Copy content" }));
    assert.ok(view.getByRole("button", { name: "Fork conversation" }));
    assert.ok(view.getByRole("button", { name: "Regenerate response" }));
  });
});

test("valid assistant updates render their latest settled content and actions", async (t) => {
  const reloads: Array<string | null> = [];
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = renderMessageList(t, {
    initialMessages: [
      userMessage("valid-user"),
      assistantMessage("valid-assistant"),
    ],
    onControls: (nextControls) => {
      controls.current = nextControls;
    },
    reloads,
  });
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
  assert.ok(view.getByRole("button", { name: "Copy content" }));
  assert.ok(view.getByRole("button", { name: "Fork conversation" }));
});

test("malformed assistant retries only its canonical user parent after settlement", async (t) => {
  const reloads: Array<string | null> = [];
  const controls = { current: null as RuntimeHarnessControls | null };
  const view = renderMessageList(t, {
    initialMessages: [
      userMessage("retry-user"),
      userMessage("malformed-assistant"),
    ],
    initialRunning: true,
    onControls: (nextControls) => {
      controls.current = nextControls;
    },
    reloads,
  });

  assert.equal(view.queryByRole("button", { name: "Retry" }), null);
  assert.deepEqual(reloads, []);
  assert.ok(controls.current);
  const runtimeControls = controls.current;

  await act(async () => {
    runtimeControls.updateRunning(false);
  });
  await userEvent
    .setup()
    .click(await view.findByRole("button", { name: "Retry" }));
  await waitFor(() => assert.deepEqual(reloads, ["retry-user"]));
});

test("inherited history permits another fork only at its seed and owned turns retain actions", async (t) => {
  const reloads: Array<string | null> = [];
  const forks: string[] = [];
  const controls = { current: null as RuntimeHarnessControls | null };
  const inheritedHuman: PdfChatMessage = {
    ...userMessage("inherited-user"),
    metadata: { checkpoint_actions: "none" },
  };
  const inheritedAssistant: PdfChatMessage = {
    ...assistantMessage("inherited-assistant", "Earlier inherited answer"),
    metadata: { checkpoint_actions: "none" },
  };
  const seed: PdfChatMessage = {
    ...assistantMessage("seed-assistant", "Inherited seed answer"),
    metadata: { checkpoint_actions: "fork" },
  };
  const inherited = [inheritedHuman, inheritedAssistant, seed];
  const view = renderMessageList(t, {
    initialMessages: inherited,
    onControls: (value) => {
      controls.current = value;
    },
    reloads,
    forks,
  });
  await view.findByText("Inherited seed answer");
  assert.ok(view.getByText("Earlier inherited answer"));
  assert.equal(view.queryByRole("button", { name: "Edit" }), null);
  assert.equal(
    view.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
  assert.equal(
    view.getAllByRole("button", { name: "Fork conversation" }).length,
    1,
  );
  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Fork conversation" }));
  assert.deepEqual(forks, ["seed-assistant"]);

  assert.ok(controls.current);
  const mountedControls = controls.current;
  await act(async () => {
    mountedControls.updateMessages([
      ...inherited,
      userMessage("owned-user", "New question"),
      assistantMessage("owned-assistant", "New answer"),
    ]);
  });
  await view.findByText("New answer");
  assert.equal(view.getAllByRole("button", { name: "Edit" }).length, 1);
  assert.equal(
    view.getAllByRole("button", { name: "Fork conversation" }).length,
    2,
  );
  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Regenerate response" }));
  await waitFor(() => assert.deepEqual(reloads, ["owned-user"]));
});

test("inherited human tail cannot retry even when an assistant payload is malformed", async (t) => {
  const controls = { current: null as RuntimeHarnessControls | null };
  const inherited: PdfChatMessage = {
    ...userMessage("inherited-user"),
    metadata: { checkpoint_actions: "none" },
  };
  const view = renderMessageList(t, {
    initialMessages: [inherited],
    onControls: (value) => {
      controls.current = value;
    },
    reloads: [],
  });
  await view.findByText("Question");
  assert.equal(view.queryByRole("button", { name: "Retry response" }), null);
  assert.equal(view.queryByRole("button", { name: "Edit" }), null);

  assert.ok(controls.current);
  const mountedControls = controls.current;
  await act(async () => {
    mountedControls.updateMessages([
      inherited,
      userMessage("malformed-assistant"),
    ]);
  });
  assert.equal(view.queryByRole("button", { name: "Retry" }), null);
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
