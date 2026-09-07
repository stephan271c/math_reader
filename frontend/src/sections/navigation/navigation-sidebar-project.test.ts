import "@/test/dom-test-setup";

import { fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement } from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/api/backend";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { PROJECT_NAME_MAX_LENGTH } from "@/sections/navigation/project-rename-policy";
import {
  createDeferred,
  initialData,
  installSidebarFetchMock,
  lastToast,
  SidebarHarness,
  threadFixture,
} from "./navigation-sidebar-test-support";

test("empty project folder sidebar can create and select a project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects: ProjectRead[] = [];
  const data = initialData({
    activeProjectId: "",
    projects,
    threads: undefined,
  });
  const createCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: { "created-project": [] },
    onCreateProject: (name) => {
      createCalls.push(name);
      return { id: "created-project", name };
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

  await view.findByRole("heading", { name: "Projects" });
  assert.equal(view.queryAllByText("No projects yet.").length, 0);

  const projectNameInput = view.getByPlaceholderText(
    "Project name",
  ) as HTMLInputElement;
  assert.equal(projectNameInput.maxLength, PROJECT_NAME_MAX_LENGTH);
  await user.type(projectNameInput, "x".repeat(PROJECT_NAME_MAX_LENGTH + 1));
  assert.equal(projectNameInput.value.length, PROJECT_NAME_MAX_LENGTH);
  await user.clear(projectNameInput);
  await user.type(projectNameInput, "Created Project");
  await user.click(view.getByTitle("Create project"));

  await view.findByRole("button", { name: "Created Project" });
  await waitFor(() => {
    assert.deepEqual(createCalls, ["Created Project"]);
    assert.equal(latestSearchParams.get("projectId"), "created-project");
    assert.equal(latestSearchParams.get("threadId"), null);
  });
});

test("selected project row delete after returning to projects selects the fallback project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const deleteCalls: string[] = [];
  const cancelledProjects: unknown[] = [];
  const cancelledThreads: unknown[] = [];
  const destructiveEvents: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      destructiveEvents.push("delete");
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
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
      runtimeActions: {
        detachProjectReaders: (target) => {
          cancelledProjects.push(target);
          destructiveEvents.push("detach");
        },
        detachThreadReader: (target) => {
          cancelledThreads.push(target);
        },
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await user.click(await view.findByLabelText("Back to projects"));
  assert.equal(
    view
      .getByRole("button", { name: "Project 1", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-1"]);
    assert.equal(
      view
        .getByRole("button", { name: "Project 2", exact: true })
        .getAttribute("aria-current"),
      "true",
    );
  });
  assert.deepEqual(cancelledProjects, [{ projectId: "project-1" }]);
  assert.deepEqual(cancelledThreads, []);
  assert.deepEqual(destructiveEvents, ["delete", "detach"]);
  assert.ok(view.getByRole("heading", { name: "Projects" }));
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
});

test("selected project row rename after returning to projects preserves selection", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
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

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await user.click(await view.findByLabelText("Back to projects"));
  assert.equal(
    view
      .getByRole("button", { name: "Project 1", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 1 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Project 1 Renamed" },
    ]);
  });
  assert.ok(view.getByRole("heading", { name: "Projects" }));
  assert.equal(
    view
      .getByRole("button", { name: "Project 1 Renamed", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), null);
});

test("pending project rename shows a spinner and rejects duplicate submission", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [{ id: "project-1", name: "Project 1" }];
  const data = initialData({ projects, threads: undefined });
  const renameCompletion = createDeferred<ProjectRead>();
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: { "project-1": [] },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      return renameCompletion.promise;
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText(
    "Rename project Project 1",
  ) as HTMLInputElement;
  await user.clear(renameInput);
  await user.type(renameInput, "Pending project{Enter}");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Pending project" },
    ]);
    assert.equal(renameInput.disabled, true);
  });
  const form = renameInput.closest("form");
  assert.ok(form);
  assert.ok(form.querySelector(".animate-spin"));

  fireEvent.submit(form);
  fireEvent.blur(form, { relatedTarget: null });
  assert.deepEqual(renameCalls, [
    { projectId: "project-1", name: "Pending project" },
  ]);

  act(() => {
    renameCompletion.resolve({ id: "project-1", name: "Pending project" });
  });
  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 1").length,
      0,
    );
  });
});

test("selected project row rename no-op after returning to projects closes without mutating", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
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
  await user.click(await view.findByLabelText("Back to projects"));
  assert.equal(
    view
      .getByRole("button", { name: "Project 1", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.click(renameInput);
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 1").length,
      0,
    );
  });
  assert.deepEqual(renameCalls, []);
  assert.equal(
    view
      .getByRole("button", { name: "Project 1", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  assert.equal(renameInput.isConnected, false);
});

test("selected project row delete after returning to projects cancels another project rename", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
    },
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
  await user.click(await view.findByLabelText("Back to projects"));
  assert.equal(
    view
      .getByRole("button", { name: "Project 1", exact: true })
      .getAttribute("aria-current"),
    "true",
  );
  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 2");
  fireEvent.change(renameInput, {
    target: { value: "Unsubmitted project draft" },
  });

  await user.click(view.getByLabelText("Project actions for Project 1"));
  await act(async () => {
    fireEvent.click(view.getByRole("menuitem", { name: "Delete" }));
  });

  const dialog = await view.findByRole("dialog", { name: "Delete project?" });
  assert.deepEqual(renameCalls, []);
  assert.equal(view.queryAllByLabelText("Rename project Project 2").length, 0);
  assert.match(dialog.textContent ?? "", /Project 1/);
});

test("project inline rename handles blank unchanged escape and conflict cases", async (t) => {
  t.mock.method(console, "error", () => undefined);
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameAttempts: Array<{ name: string; projectId: string }> = [];
  const toastCount = toast.getToasts().length;
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameAttempts.push({ projectId, name });
      if (name === "Conflict Name") {
        return Response.json(
          {
            error: {
              code: "project_name_conflict",
              message: "Project name already exists.",
              request_id: "req_project_name_conflict",
            },
          },
          { status: 409 },
        );
      }
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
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

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  let renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Escaped Name");
  await user.keyboard("[Escape]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.ok(view.getByRole("button", { name: "Project 2" }));
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Conflict Name");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
  });
  assert.deepEqual(renameAttempts, [
    { projectId: "project-2", name: "Conflict Name" },
  ]);
  assert.equal(lastToast().title, "Could not rename project");
  assert.equal(lastToast().description, "Project name already exists.");
  assert.ok(view.getByLabelText("Rename project Project 2"));
});

test("project row menu rename active project keeps selection and delete falls back", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const deleteCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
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

  await user.click(await view.findByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 1 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Project 1 Renamed" },
    ]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  assert.equal(latestSearchParams.get("documentIds"), "doc-a");

  await user.click(
    await view.findByLabelText("Project actions for Project 1 Renamed"),
  );
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-1"]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
});

test("project row delete cancels active row rename before opening dialog", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
    },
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

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 2");
  fireEvent.change(renameInput, { target: { value: "Row Draft" } });

  await user.click(view.getByLabelText("Project actions for Project 1"));
  await act(async () => {
    fireEvent.click(view.getByRole("menuitem", { name: "Delete" }));
  });

  const dialog = view.getByRole("dialog", { name: "Delete project?" });
  assert.deepEqual(renameCalls, []);
  assert.equal(view.queryAllByLabelText("Rename project Project 2").length, 0);
  assert.match(dialog.textContent ?? "", /Project 1/);
});

test("project row menu rename and delete target a non-active project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const deleteCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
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

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 2 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-2", name: "Project 2 Renamed" },
    ]);
  });

  await user.click(
    await view.findByLabelText("Project actions for Project 2 Renamed"),
  );
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  assert.ok(view.getByRole("dialog", { name: "Delete project?" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-2"]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  assert.equal(latestSearchParams.get("documentIds"), "doc-a");
});
