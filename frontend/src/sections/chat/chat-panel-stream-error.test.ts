import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast } from "sonner";

import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  initialWorkspaceData,
  installFetchMock,
  threadFixture,
} from "@/sections/chat/hooks/use-chat-actions-test-utils";
import {
  ChatPanelHarness,
  installNextImageTestDouble,
} from "./chat-panel-test-utils";

test("ChatPanel shows one stream failure toast at the UI boundary", async (t) => {
  installNextImageTestDouble();
  const { ChatPanel } = await import("@/sections/chat/chat-panel");
  const toastCount = toast.getToasts().length;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return new Response("stream failed", { status: 500 });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  }).toString();
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const view = render(
    createElement(ChatPanelHarness, {
      children: createElement(ChatPanel),
      initialSearchParams,
      queryClient,
    }),
  );
  const user = userEvent.setup();
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, "new prompt");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
  });

  view.rerender(
    createElement(ChatPanelHarness, {
      children: createElement(ChatPanel),
      initialSearchParams,
      queryClient,
    }),
  );

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(toast.getToasts().length, toastCount + 1);
});
