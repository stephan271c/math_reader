import "@/test/dom-test-setup";

import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement } from "react";

import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  initialData,
  installSidebarFetchMock,
  SidebarHarness,
  threadFixture,
} from "./navigation-sidebar-test-support";

test("project row action menu supports keyboard navigation", async (t) => {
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

  const actionsButton = await view.findByLabelText(
    "Project actions for Project 2",
  );
  act(() => {
    actionsButton.focus();
  });
  await user.keyboard("[ArrowDown]");

  const renameItem = await view.findByRole("menuitem", { name: "Rename" });
  await waitFor(() => {
    assert.equal(document.activeElement === renameItem, true);
  });
  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryAllByRole("menu").length, 0);
    assert.equal(document.activeElement === actionsButton, true);
  });

  await user.keyboard("[ArrowDown]");
  const reopenedRenameItem = await view.findByRole("menuitem", {
    name: "Rename",
  });
  await waitFor(() => {
    assert.equal(document.activeElement === reopenedRenameItem, true);
  });
  await user.keyboard("[ArrowDown]");
  const deleteItem = view.getByRole("menuitem", { name: "Delete" });
  await waitFor(() => {
    assert.equal(document.activeElement === deleteItem, true);
  });
  await user.keyboard("[ArrowUp]");
  await waitFor(() => {
    assert.equal(document.activeElement === reopenedRenameItem, true);
  });
  await user.keyboard("[Enter]");

  const renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Keyboard Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-2", name: "Keyboard Renamed" },
    ]);
  });
});

test("project action menu renders in the overlay portal container", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [],
      "project-2": [],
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
      withOverlayPortalContainer: true,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));

  const portalContainer = view.getByTestId("overlay-portal-container");
  const menu = view.getByRole("menu");
  assert.equal(portalContainer.contains(menu), true);
});

test("project delete dialog renders in the overlay portal container", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [],
      "project-2": [],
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
      withOverlayPortalContainer: true,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Delete" }));

  const portalContainer = view.getByTestId("overlay-portal-container");
  const dialog = view.getByRole("dialog", { name: "Delete project?" });
  assert.equal(portalContainer.contains(dialog), true);

  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Delete project?" }), null);
  });
});
