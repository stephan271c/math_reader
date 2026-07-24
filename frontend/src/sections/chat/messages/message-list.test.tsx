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
              hideToolCalls: false,
              showReasoning: true,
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
