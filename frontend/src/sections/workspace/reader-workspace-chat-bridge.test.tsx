import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import {
  type ComponentProps,
  type ComponentType,
  type ReactNode,
  useEffect,
  useState,
} from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { render, waitFor, type RenderResult } from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf-viewer-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import {
  PdfViewerDocumentProvider,
  type PdfViewerDocumentContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-document-context";
import {
  ThreadWorkspaceHandoffProvider,
  type ThreadWorkspaceHandoff,
  useThreadWorkspaceHandoff,
} from "@/sections/pdf-viewer/workspace/thread-workspace-handoff";
import { WorkspaceRuntime } from "@/views/WorkspacePage/WorkspaceRuntime";
import { ReaderWorkspaceContent } from "@/sections/workspace/reader-workspace";
import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  initialWorkspaceData,
  installFetchMock,
  threadFixture,
} from "@/sections/chat/run/use-chat-actions-test-utils";
import {
  ChatPanelHarness,
  documentFixture,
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

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

test("workspace owns New Chat routing while chat reset stays route-neutral", async (t) => {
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
        onRouteThreadId={(threadId) => committedRouteThreadIds.push(threadId)}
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

test("cross-project PDF anchor navigation writes project and thread atomically", async (t) => {
  installNextImageTestDouble();
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });

  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  t.after(() => {
    queryClient.clear();
  });

  const routeStates: Array<{ projectId: string; threadId: string | null }> = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross"
    ) {
      return Response.json(threadFixture("thread-cross", "project-2"));
    }

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross/messages"
    ) {
      return Response.json([]);
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const user = userEvent.setup();
  const view = render(
    <ChatPanelHarness
      initialSearchParams={new URLSearchParams({
        apiUrl,
        assistantId: "assistant-1",
        projectId: "project-1",
      }).toString()}
      queryClient={queryClient}
    >
      <RouteStateProbe
        onRouteState={(routeState) => routeStates.push(routeState)}
      />
      <ReaderWorkspaceContent center={<ThreadIdOnlyNavigationButton />} />
    </ChatPanelHarness>,
  );

  await user.click(
    await view.findByRole("button", { name: "Open anchor thread" }),
  );

  await waitFor(() => {
    assert.deepEqual(routeStates.at(-1), {
      projectId: "project-2",
      threadId: "thread-cross",
    });
    assert.ok(view.getByRole("heading", { name: "project-2" }));
  });
  assert.equal(
    routeStates.some(
      (routeState) =>
        routeState.projectId === "project-1" &&
        routeState.threadId === "thread-cross",
    ),
    false,
  );
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "true",
  );
});

test("no-thread workspace capture uses active project documents", async (t) => {
  installNextImageTestDouble();
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });

  const projectDocument = documentFixture("doc-active");
  const initialData = {
    ...initialWorkspaceData("project-1"),
    projectDocuments: [projectDocument],
  };
  const queryClient = createQueryClient(initialData);
  t.after(() => {
    queryClient.clear();
  });

  let workspacePatchBody: ChatThreadWorkspaceStateUpdateForApi | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-created", "project-1"));
    }

    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-created/workspace-state"
    ) {
      workspacePatchBody =
        (await request.json()) as ChatThreadWorkspaceStateUpdateForApi;
      return Response.json({ ...workspacePatchBody, schemaVersion: 1 });
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-created/runs/stream"
    ) {
      return finishedUiStream("assistant-created");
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
  const pdfViewerDocument = createPdfViewerDocumentContext({
    "viewer-active": "doc-active",
    "viewer-other-project": "doc-other-project",
  });
  const view = render(
    <ChatPanelHarness
      initialSearchParams={initialSearchParams}
      queryClient={queryClient}
    >
      <PdfViewerDocumentProvider value={pdfViewerDocument}>
        <ReaderWorkspaceContent
          center={<div data-testid="pdf-center">PDF center</div>}
        />
      </PdfViewerDocumentProvider>
    </ChatPanelHarness>,
  );

  await submitPrompt(view, user, "capture active project docs");

  await waitFor(() => {
    assert.deepEqual(workspacePatchBody, {
      activeDocumentId: "doc-active",
      openDocumentIds: ["doc-active"],
      pageByDocumentId: { "doc-active": 4 },
    });
  });
});

test("no-thread workspace capture waits for safe project documents", async (t) => {
  installNextImageTestDouble();
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });

  const queryClient = createQueryClient({
    ...initialWorkspaceData("project-1"),
    projectDocuments: undefined,
  });
  t.after(() => {
    queryClient.clear();
  });

  let projectDocumentGetCount = 0;
  const workspacePatchBodies: ChatThreadWorkspaceStateUpdateForApi[] = [];
  const handoffs: Array<ThreadWorkspaceHandoff | null> = [];

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      projectDocumentGetCount += 1;
      return new Response("Project documents failed", { status: 500 });
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-created", "project-1"));
    }

    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-created/workspace-state"
    ) {
      const workspacePatchBody =
        (await request.json()) as ChatThreadWorkspaceStateUpdateForApi;
      workspacePatchBodies.push(workspacePatchBody);
      return Response.json({ ...workspacePatchBody, schemaVersion: 1 });
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-created/runs/stream"
    ) {
      return finishedUiStream("assistant-created");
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
  const pdfViewerDocument = createPdfViewerDocumentContext({
    "viewer-active": "doc-active",
    "viewer-other-project": "doc-other-project",
  });
  const view = render(
    <ChatPanelHarness
      initialSearchParams={initialSearchParams}
      queryClient={queryClient}
    >
      <ThreadWorkspaceHandoffProvider>
        <ThreadWorkspaceHandoffProbe
          onHandoff={(handoff) => handoffs.push(handoff)}
        />
        <PdfViewerDocumentProvider value={pdfViewerDocument}>
          <ReaderWorkspaceContent
            center={<div data-testid="pdf-center">PDF center</div>}
          />
        </PdfViewerDocumentProvider>
      </ThreadWorkspaceHandoffProvider>
    </ChatPanelHarness>,
  );

  await waitFor(() => {
    assert.equal(projectDocumentGetCount, 1);
  });

  await submitPrompt(view, user, "capture waits for project docs");

  assert.deepEqual(workspacePatchBodies, []);
  assert.equal(
    handoffs.some((handoff) => handoff !== null),
    false,
  );
});

test("workspace runtime provider order mounts shell and E2E bridge", async (t) => {
  installNextImageTestDouble();
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const previousE2E = process.env.NEXT_PUBLIC_E2E;
  const previousMatchMedia = window.matchMedia;
  process.env.NEXT_PUBLIC_E2E = "1";
  window.matchMedia =
    previousMatchMedia ??
    (() =>
      ({
        addEventListener: () => undefined,
        addListener: () => undefined,
        dispatchEvent: () => false,
        matches: false,
        media: "",
        onchange: null,
        removeEventListener: () => undefined,
        removeListener: () => undefined,
      }) as MediaQueryList);
  t.after(() => {
    if (previousE2E === undefined) {
      delete process.env.NEXT_PUBLIC_E2E;
    } else {
      process.env.NEXT_PUBLIC_E2E = previousE2E;
    }
    window.matchMedia = previousMatchMedia;
    delete (
      window as typeof window & {
        __mathReaderSetPendingSelection?: unknown;
      }
    ).__mathReaderSetPendingSelection;
  });

  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  t.after(() => {
    queryClient.clear();
  });
  installFetchMock(t, (request) => {
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const view = render(
    <WorkspaceRuntimeHarness
      initialSearchParams={new URLSearchParams({
        apiUrl,
        assistantId: "assistant-1",
        projectId: "project-1",
      }).toString()}
      queryClient={queryClient}
    />,
  );

  assert.ok(await view.findByTestId("reader-workspace"));
  await waitFor(() => {
    assert.equal(
      typeof (
        window as typeof window & {
          __mathReaderSetPendingSelection?: unknown;
        }
      ).__mathReaderSetPendingSelection,
      "function",
    );
  });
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

function RouteStateProbe({
  onRouteState,
}: {
  onRouteState: (routeState: {
    projectId: string;
    threadId: string | null;
  }) => void;
}) {
  const { projectId, threadId } = useWorkspaceRouteState();

  useEffect(() => {
    onRouteState({ projectId, threadId: threadId ?? null });
  }, [onRouteState, projectId, threadId]);

  return null;
}

function ThreadIdOnlyNavigationButton() {
  const { selectThreadById } = useWorkspaceNavigation();

  return (
    <button type="button" onClick={() => selectThreadById("thread-cross")}>
      Open anchor thread
    </button>
  );
}

function ThreadWorkspaceHandoffProbe({
  onHandoff,
}: {
  onHandoff: (handoff: ThreadWorkspaceHandoff | null) => void;
}) {
  const { threadWorkspaceHandoff } = useThreadWorkspaceHandoff();

  useEffect(() => {
    onHandoff(threadWorkspaceHandoff);
  }, [onHandoff, threadWorkspaceHandoff]);

  return null;
}

function WorkspaceRuntimeHarness({
  initialSearchParams,
  queryClient,
}: {
  initialSearchParams: string;
  queryClient: ReturnType<typeof createQueryClient>;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  return (
    <OptionalChildrenNuqsTestingAdapter
      hasMemory
      searchParams={searchParams}
      onUrlUpdate={(event) => {
        setSearchParams(new URLSearchParams(event.searchParams));
      }}
    >
      <QueryClientProvider client={queryClient}>
        <SearchParamsContext.Provider value={searchParams}>
          <WorkspaceRuntime />
        </SearchParamsContext.Provider>
      </QueryClientProvider>
    </OptionalChildrenNuqsTestingAdapter>
  );
}

function createPdfViewerDocumentContext(
  backendDocumentByViewerId: Record<string, string>,
): PdfViewerDocumentContextValue {
  const viewerDocumentByBackendId = Object.fromEntries(
    Object.entries(backendDocumentByViewerId).map(
      ([viewerDocumentId, backendDocumentId]) => [
        backendDocumentId,
        viewerDocumentId,
      ],
    ),
  );
  return {
    activateDocument: () => undefined,
    closeDocument: async () => undefined,
    currentPageByDocument: {
      "viewer-active": 4,
      "viewer-other-project": 9,
    },
    isDocumentOpen: (documentId) =>
      Object.hasOwn(backendDocumentByViewerId, documentId) ||
      Object.hasOwn(viewerDocumentByBackendId, documentId),
    isReady: true,
    openDocument: async () => undefined,
    viewerIdentity: {
      backendDocumentIdForViewerId: (viewerDocumentId) =>
        backendDocumentByViewerId[viewerDocumentId] ?? null,
      openViewerDocumentIdForBackendId: (backendDocumentId) =>
        viewerDocumentByBackendId[backendDocumentId] ?? null,
    },
    viewerState: {
      activeDocumentId: "viewer-active",
      documents: {
        "viewer-active": createProjectViewerDocumentSnapshot({
          error: null,
          id: "doc-active",
          name: "Active.pdf",
          status: "loaded",
        }),
        "viewer-other-project": createProjectViewerDocumentSnapshot({
          error: null,
          id: "doc-other-project",
          name: "Other.pdf",
          status: "loaded",
        }),
      },
      openDocumentIds: ["viewer-active", "viewer-other-project"],
    },
  };
}
