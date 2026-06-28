import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, useState, type ReactNode } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import NextImage from "next/image";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { toast } from "sonner";

import { PdfViewerActionsContext } from "@/providers/PdfViewer";
import { useProjectWorkspaceSync } from "@/providers/Project";
import { StreamProvider, useStreamContext } from "@/providers/Stream";
import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  pdfViewerActions,
  runContext,
  threadFixture,
  type RuntimeControls,
} from "@/providers/chat-runtime-test-utils";

function WorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function RuntimeControlsProbe({
  onControls,
}: {
  onControls: (controls: RuntimeControls) => void;
}) {
  const stream = useStreamContext();

  useEffect(() => {
    onControls({
      edit: stream.edit,
      rerun: stream.rerun,
      stop: stream.stop,
      submit: stream.submit,
    });
  }, [onControls, stream.edit, stream.rerun, stream.stop, stream.submit]);

  return null;
}

function ChatPanelHarness({
  children,
  initialSearchParams,
  onUrlUpdate = () => {},
}: {
  children: ReactNode;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
}) {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const [queryClient] = useState(() => createQueryClient(initialData));
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          TestFragment,
          null,
          createElement(WorkspaceSyncProbe),
          createElement(PdfViewerActionsContext.Provider, {
            children: createElement(StreamProvider, { children }),
            value: pdfViewerActions,
          }),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    onUrlUpdate: (event) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    searchParams,
  });
}

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

function installNextImageTestDouble() {
  const imageModule = NextImage as unknown as {
    $$typeof?: symbol;
    render?: (
      props: {
        alt: string;
        className?: string;
        height: number;
        priority?: boolean;
        src: string;
        width: number;
      },
    ) => ReactNode;
  };
  imageModule.$$typeof = Symbol.for("react.forward_ref");
  imageModule.render = function TestImage(props: {
      alt: string;
      className?: string;
      height: number;
      priority?: boolean;
      src: string;
      width: number;
    }) {
    const { priority: _priority, ...imageProps } = props;
    return createElement("img", imageProps);
  };
}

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
    }),
  );

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(toast.getToasts().length, toastCount + 1);
});
