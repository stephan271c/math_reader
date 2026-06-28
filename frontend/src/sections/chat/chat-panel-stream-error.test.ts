import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  runContext,
  threadFixture,
  type RuntimeControls,
} from "@/providers/chat-runtime-test-utils";
import {
  ChatPanelHarness,
  RuntimeControlsProbe,
  TestFragment,
  installNextImageTestDouble,
} from "./chat-panel-test-utils";

test("ChatPanel shows one stream failure toast at the UI boundary", async (t) => {
  installNextImageTestDouble();
  const { ChatPanel } = await import("@/sections/chat/chat-panel");
  let runtimeControls: RuntimeControls | null = null;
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
  const view = render(
    createElement(ChatPanelHarness, {
      children: createElement(
        TestFragment,
        null,
        createElement(ChatPanel),
        createElement(RuntimeControlsProbe, {
          onControls: (controls) => {
            runtimeControls = controls;
          },
        }),
      ),
      initialSearchParams,
      queryClient,
    }),
  );

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      { messages: [humanMessage("human-new", "new prompt")] },
      { context: runContext("project-1") },
    );
  });

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
  });

  view.rerender(
    createElement(ChatPanelHarness, {
      children: createElement(
        TestFragment,
        null,
        createElement(ChatPanel),
        createElement(RuntimeControlsProbe, {
          onControls: (controls) => {
            runtimeControls = controls;
          },
        }),
      ),
      initialSearchParams,
      queryClient,
    }),
  );

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(toast.getToasts().length, toastCount + 1);
});
