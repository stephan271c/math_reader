import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { useState } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  AssistantRuntimeProvider,
  ThreadPrimitive,
  useExternalStoreRuntime,
  type ThreadMessageLike,
} from "@assistant-ui/react";

import {
  ChatStreamError,
  PUBLIC_CHAT_STREAM_ERROR,
  parseResumableChatStreamId,
} from "@/lib/chat/chat-stream-error";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { AssistantMessage, AssistantMessageErrorFallback } from "./ai";

ensureCssModuleHooks();

const STREAM_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";

function AssistantErrorHarness({
  isRunning = false,
  onRetry,
  renderMessage = false,
}: Readonly<{
  isRunning?: boolean;
  onRetry?: () => void;
  renderMessage?: boolean;
}>) {
  const streamId = parseResumableChatStreamId(STREAM_ID);
  assert.ok(streamId);
  const [messages] = useState<ThreadMessageLike[]>([
    {
      content: [],
      id: "failed-assistant",
      role: "assistant",
      status: {
        type: "incomplete",
        reason: "error",
        error: new ChatStreamError(streamId).value as never,
      },
    },
  ]);
  const runtime = useExternalStoreRuntime({
    convertMessage: (message) => message,
    isRunning,
    messages,
    onNew: async () => undefined,
  });
  const emptyAssistant = {
    id: "failed-assistant",
    parts: [],
    role: "assistant",
  } satisfies AssistantChatMessage;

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
        <ThreadPrimitive.Root>
          <ThreadPrimitive.Messages>
            {({ message }) =>
              message.role === "assistant" ? (
                renderMessage ? (
                  <AssistantMessage
                    isLoading
                    message={emptyAssistant}
                    messageId={message.id}
                  />
                ) : (
                  <AssistantMessageErrorFallback onRetry={onRetry} />
                )
              ) : null
            }
          </ThreadPrimitive.Messages>
        </ThreadPrimitive.Root>
      </PdfViewerHighlightContext.Provider>
    </AssistantRuntimeProvider>
  );
}

test("assistant error card exposes a selectable stream reference beside Retry", async () => {
  let retries = 0;
  const view = render(
    <AssistantErrorHarness
      onRetry={() => {
        retries += 1;
      }}
    />,
  );

  assert.ok(await view.findByText(PUBLIC_CHAT_STREAM_ERROR));
  const reference = view.getByLabelText(`Support reference ${STREAM_ID}`);
  assert.equal(reference.textContent, STREAM_ID);
  assert.ok(reference.classList.contains("select-all"));
  assert.ok(view.getByRole("alert").contains(reference));
  await userEvent.setup().click(view.getByRole("button", { name: "Retry" }));
  assert.equal(retries, 1);
});

test("terminal error remains visible while backend observation is running", async () => {
  const view = render(<AssistantErrorHarness isRunning renderMessage />);

  assert.ok(await view.findByText(PUBLIC_CHAT_STREAM_ERROR));
  assert.equal(
    view.getByLabelText(`Support reference ${STREAM_ID}`).textContent,
    STREAM_ID,
  );
});
