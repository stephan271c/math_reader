import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { useEffect } from "react";
import { render, waitFor, type RenderResult } from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";

import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { ReaderWorkspaceContent } from "@/sections/workspace/reader-workspace";
import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  initialWorkspaceData,
  installFetchMock,
  threadFixture,
} from "@/sections/chat/hooks/use-chat-actions-test-utils";
import {
  ChatPanelHarness,
  installNextImageTestDouble,
} from "@/sections/chat/chat-panel-test-utils";

const cssLoaderSource = `
export async function load(url, context, nextLoad) {
  if (url.endsWith(".css")) {
    return {
      format: "module",
      shortCircuit: true,
      source: "export default {};"
    };
  }

  return nextLoad(url, context);
}
`;

register(
  `data:text/javascript,${encodeURIComponent(cssLoaderSource)}`,
  import.meta.url,
);

test("workspace wires the chat-owned New Chat command to header and sidebar entry points", async (t) => {
  installNextImageTestDouble();
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });

  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  t.after(() => {
    queryClient.clear();
  });

  const committedRouteThreadIds: Array<string | null> = [];
  let createThreadCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createThreadCount += 1;
      if (createThreadCount === 1) {
        return Response.json(threadFixture("thread-header", "project-1"));
      }
      return new Promise(() => {});
    }

    if (
      request.method === "POST" &&
      /^\/api\/v1\/chat\/threads\/[^/]+\/runs\/stream$/.test(url.pathname)
    ) {
      return finishedUiStream(`assistant-${createThreadCount}`);
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const user = userEvent.setup();
  const initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  }).toString();
  const view = render(
    <ChatPanelHarness
      initialSearchParams={initialSearchParams}
      queryClient={queryClient}
    >
      <RouteThreadProbe
        onRouteThreadId={(threadId) =>
          committedRouteThreadIds.push(threadId)
        }
      />
      <ReaderWorkspaceContent
        center={<div data-testid="pdf-center">PDF center</div>}
      />
    </ChatPanelHarness>,
  );

  const sidebarNewThreadButton = await view.findByRole("button", {
    name: "New thread in project-1",
  });
  await waitFor(() => {
    assert.equal(sidebarNewThreadButton.hasAttribute("disabled"), false);
  });

  await submitPrompt(view, user, "header path prompt");

  await waitFor(() => {
    assert.equal(committedRouteThreadIds.at(-1), "thread-header");
  });

  await user.click(view.getByRole("button", { name: "New chat" }));

  await waitFor(() => {
    assert.equal(committedRouteThreadIds.at(-1), null);
    assert.equal(view.queryByText("header path prompt"), null);
    assert.equal(view.queryByText("Hello stream"), null);
  });
  await waitForComposerFocus(view);

  await submitDraftPrompt(view, user, "sidebar path prompt");

  await waitFor(() => {
    assert.equal(createThreadCount, 2);
    assert.equal(committedRouteThreadIds.at(-1), null);
    assert.ok(view.getByText("sidebar path prompt"));
    assert.ok(view.getByRole("button", { name: "Cancel" }));
  });

  await user.click(sidebarNewThreadButton);

  await waitFor(() => {
    assert.equal(committedRouteThreadIds.at(-1), null);
    assert.equal(view.queryByText("sidebar path prompt"), null);
    assert.equal(view.queryByRole("button", { name: "Cancel" }), null);
  });
  await waitForComposerFocus(view);
});

async function submitPrompt(
  view: RenderResult,
  user: UserEvent,
  prompt: string,
) {
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, prompt);
  await user.click(view.getByRole("button", { name: "Send" }));

  assert.ok(await view.findByText(prompt));
  assert.ok(await view.findByText("Hello stream"));
}

async function submitDraftPrompt(
  view: RenderResult,
  user: UserEvent,
  prompt: string,
) {
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, prompt);
  await user.click(view.getByRole("button", { name: "Send" }));

  assert.ok(await view.findByText(prompt));
}

async function waitForComposerFocus(view: RenderResult) {
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  await waitFor(() => {
    assert.equal(document.activeElement, input);
  });
}

function RouteThreadProbe({
  onRouteThreadId,
}: {
  onRouteThreadId: (threadId: string | null) => void;
}) {
  const { threadId } = useWorkspaceRouteState();

  useEffect(() => {
    onRouteThreadId(threadId ?? null);
  }, [onRouteThreadId, threadId]);

  return null;
}
