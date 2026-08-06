import "@/test/dom-test-setup";

import { fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement } from "react";

import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { ThemeProvider } from "@/providers/theme-provider";
import {
  documentFixture,
  initialData,
  installSidebarFetchMock,
  SidebarHarness,
  threadFixture,
} from "./navigation-sidebar-test-support";

function assertButtonOrder(buttons: HTMLElement[]) {
  for (let index = 1; index < buttons.length; index += 1) {
    assert.ok(
      buttons[index - 1]!.compareDocumentPosition(buttons[index]!) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    );
  }
}

test("default sidebar shows project folders instead of the old threads/projects switch", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await view.findByRole("heading", { name: "Projects" });
  assert.ok(view.getByRole("button", { name: "Project 1" }));
  assert.equal(view.getAllByRole("button", { name: "Settings" }).length, 1);
  assertButtonOrder([
    view.getByRole("button", { name: "Settings" }),
    await view.findByRole("button", { name: "Switch to dark mode" }),
    view.getByRole("button", { name: "New project" }),
    view.getByRole("button", { name: "Collapse navigation panel" }),
  ]);
  assert.equal(view.queryAllByRole("heading", { name: "Threads" }).length, 0);
  assert.equal(view.queryAllByRole("button", { name: "Projects" }).length, 0);
});

test("project folder expands latest threads and Show more appends ten", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 30 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 1" }));

  const visibleThreadTitle = await view.findByText("Thread project-1 4");
  const visibleThreadButton = visibleThreadTitle.closest("button");
  assert.ok(visibleThreadButton);
  assert.equal(visibleThreadButton.querySelector("svg"), null);
  assert.ok(visibleThreadTitle.classList.contains("truncate"));
  assert.equal(view.queryAllByText("Thread project-1 5").length, 0);
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "6");

  await user.click(view.getByRole("button", { name: "Show more" }));

  await view.findByText("Thread project-1 14");
  assert.equal(view.queryAllByText("Thread project-1 15").length, 0);
  assert.equal(threadRequests[1].searchParams.get("offset"), "5");
  assert.equal(threadRequests[1].searchParams.get("limit"), "11");
});

test("project folder hides Show more without an over-fetch row", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 5 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 1" }));

  await view.findByText("Thread project-1 4");
  assert.equal(view.queryAllByRole("button", { name: "Show more" }).length, 0);
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "6");
});

test("cross-project thread click writes project and thread together and opens Chats detail", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [documentFixture("doc-a", "Document A.pdf")];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 0)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  await user.click(await view.findByText("Thread project-2 1"));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-2");
    assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
    assert.equal(latestSearchParams.get("documentIds"), "doc-a");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "true",
  );
  assert.equal(view.getAllByRole("button", { name: "Settings" }).length, 1);

  await user.click(view.getByLabelText("Back to projects"));

  assert.ok(view.getByRole("heading", { name: "Projects" }));
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
});

test("project row plus opens a new-thread detail without a duplicate header shortcut", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({
    projectDocuments: [
      documentFixture("doc-a", "Document A.pdf"),
      documentFixture("doc-b", "Document B.pdf"),
    ],
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a,doc-b",
    projectId: "project-1",
  });
  const urlUpdates: URLSearchParams[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(
      ThemeProvider,
      null,
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: latestSearchParams.toString(),
        onUrlUpdate: (event) => {
          latestSearchParams = new URLSearchParams(event.searchParams);
          urlUpdates.push(latestSearchParams);
        },
      }),
    ),
  );

  await user.click(
    await view.findByRole("button", { name: "Switch to dark mode" }),
  );
  await view.findByRole("button", { name: "Switch to light mode" });
  assert.equal(document.documentElement.classList.contains("dark"), true);

  await user.click(await view.findByLabelText("New thread in Project 1"));

  await view.findByLabelText("Back to projects");
  assert.equal(view.queryAllByLabelText("New thread in Project 1").length, 0);
  assertButtonOrder([
    view.getByRole("button", { name: "Settings" }),
    await view.findByRole("button", { name: "Switch to light mode" }),
    view.getByRole("button", { name: "Project actions for Project 1" }),
    view.getByRole("button", { name: "Collapse navigation panel" }),
  ]);
  assert.equal(document.documentElement.classList.contains("dark"), true);
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
  assert.deepEqual(
    urlUpdates.map((params) => ({
      documentIds: params.get("documentIds"),
      projectId: params.get("projectId"),
      threadId: params.get("threadId"),
    })),
    [{ documentIds: null, projectId: "project-1", threadId: null }],
  );
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
  await user.click(await view.findByText("Thread project-1 1"));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "true",
  );
});

test("documents toggle renders upload and selected project document rows", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({
    projectDocuments: [
      documentFixture("doc-a", "Document A.pdf"),
      documentFixture("doc-1", "Project Document.pdf"),
    ],
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await user.click(view.getByRole("button", { name: "Documents" }));

  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.ok(view.getByRole("button", { name: "Upload PDF" }));
  assert.ok(await view.findByText("Document A.pdf"));
  assert.ok(await view.findByText("Project Document.pdf"));
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
});

test("selected project history fetches fifty then appends ten near the bottom", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const originalIntersectionObserver = globalThis.IntersectionObserver;
  const intersectionTriggers: Array<() => void> = [];
  class ControlledIntersectionObserver {
    readonly root = null;
    readonly rootMargin = "";
    readonly thresholds = [];

    constructor(private readonly callback: IntersectionObserverCallback) {}

    disconnect() {}
    observe(target: Element) {
      intersectionTriggers.push(() =>
        this.callback(
          [{ isIntersecting: true, target } as IntersectionObserverEntry],
          this as unknown as IntersectionObserver,
        ),
      );
    }
    takeRecords() {
      return [];
    }
    unobserve() {}
  }
  Object.defineProperty(globalThis, "IntersectionObserver", {
    configurable: true,
    value: ControlledIntersectionObserver,
    writable: true,
  });
  t.after(() => {
    if (originalIntersectionObserver) {
      Object.defineProperty(globalThis, "IntersectionObserver", {
        configurable: true,
        value: originalIntersectionObserver,
        writable: true,
      });
    } else {
      delete (globalThis as { IntersectionObserver?: unknown })
        .IntersectionObserver;
    }
  });

  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 60 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));

  await view.findByText("Thread project-1 49");
  assert.equal(view.queryAllByText("Thread project-1 50").length, 0);
  await act(async () => {
    for (const trigger of intersectionTriggers) {
      trigger();
    }
  });
  await view.findByText("Thread project-1 59");
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "51");
  assert.equal(threadRequests[1].searchParams.get("offset"), "50");
  assert.equal(threadRequests[1].searchParams.get("limit"), "11");
  assert.equal(view.queryAllByText("Thread project-1 60").length, 0);
});

test("cross-project project plus writes the target new-thread route atomically", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [
    documentFixture("doc-a", "Document A.pdf"),
    documentFixture("doc-b", "Document B.pdf"),
  ];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a,doc-b",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const urlUpdates: URLSearchParams[] = [];
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
        urlUpdates.push(latestSearchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 2"));

  await view.findByLabelText("Back to projects");
  await waitFor(() => {
    assert.deepEqual(
      urlUpdates.map((params) => ({
        documentIds: params.get("documentIds"),
        projectId: params.get("projectId"),
        threadId: params.get("threadId"),
      })),
      [{ documentIds: null, projectId: "project-2", threadId: null }],
    );
  });
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
});

test("rapid thread and project plus clicks leave detail on the latest action", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [documentFixture("doc-a", "Document A.pdf")];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  const projectTwoThread = await view.findByText("Thread project-2 1");
  const projectOnePlus = await view.findByLabelText("New thread in Project 1");

  await act(async () => {
    fireEvent.click(projectTwoThread);
    fireEvent.click(projectOnePlus);
  });

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-1");
    assert.equal(latestSearchParams.get("threadId"), null);
    assert.equal(latestSearchParams.get("documentIds"), null);
  });
  assert.equal(
    view.getByRole("heading", { name: "Project 1" }).textContent,
    "Project 1",
  );
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
});

test("selected project tab click is not overwritten by thread route completion", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  const projectTwoThread = await view.findByText("Thread project-2 1");

  fireEvent.click(projectTwoThread);
  fireEvent.click(await view.findByRole("button", { name: "Documents" }));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-2");
    assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.ok(view.getByRole("button", { name: "Upload PDF" }));
  await act(async () => {
    await Promise.resolve();
  });
});
