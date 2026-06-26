import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, Fragment, useEffect, useRef, useState } from "react";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ProjectSwitcher } from "./project-switcher";
import {
  initialProjectSwitcherState,
  initialProjectSwitcherStateForRequirement,
  projectDeletionLeavesWorkspaceEmpty,
  projectSwitcherReducer,
} from "./project-switcher-state";
import type { ProjectRead } from "@/lib/backend-api";

const alpha = projectFixture("project-alpha", "Alpha");
const beta = projectFixture("project-beta", "Beta");

type ProjectSwitcherLog = {
  createdNames: string[];
  deletedProjectIds: string[];
  renamedProjects: Array<{ id: string; name: string }>;
  selectedProjectIds: string[];
};

function projectFixture(id: string, name: string): ProjectRead {
  return { id, name };
}

function projectNameInput(element: HTMLElement): HTMLInputElement {
  assert.ok(element instanceof HTMLInputElement);
  return element;
}

function renderProjectSwitcherHarness({
  initialProjectId,
  initialProjects,
}: {
  initialProjectId?: string;
  initialProjects: ProjectRead[];
}) {
  const log: ProjectSwitcherLog = {
    createdNames: [],
    deletedProjectIds: [],
    renamedProjects: [],
    selectedProjectIds: [],
  };

  function Harness() {
    const [projects, setProjects] = useState(initialProjects);
    const [projectId, setProjectIdState] = useState(
      initialProjectId ?? initialProjects[0]?.id ?? "",
    );
    const projectsRef = useRef(projects);

    useEffect(() => {
      projectsRef.current = projects;
    }, [projects]);

    const activeProject =
      projects.find((project) => project.id === projectId) ?? null;

    return createElement(
      Fragment,
      null,
      createElement(ProjectSwitcher, {
        activeProject,
        createProject: async (name) => {
          const createdProject = projectFixture(
            `project-created-${log.createdNames.length + 1}`,
            name,
          );
          log.createdNames.push(name);
          setProjects((currentProjects) => [
            createdProject,
            ...currentProjects,
          ]);
          setProjectIdState(createdProject.id);
          return createdProject;
        },
        deleteProject: async (targetProjectId) => {
          log.deletedProjectIds.push(targetProjectId);
          const nextProjects = projectsRef.current.filter(
            (project) => project.id !== targetProjectId,
          );
          setProjects(nextProjects);
          setProjectIdState((currentProjectId) =>
            currentProjectId === targetProjectId
              ? (nextProjects[0]?.id ?? "")
              : currentProjectId,
          );
        },
        loading: false,
        projectId,
        projects,
        renameProject: async (targetProjectId, name) => {
          const renamedProject = projectFixture(targetProjectId, name);
          log.renamedProjects.push({ id: targetProjectId, name });
          setProjects((currentProjects) =>
            currentProjects.map((project) =>
              project.id === targetProjectId ? renamedProject : project,
            ),
          );
          return renamedProject;
        },
        setProjectId: (nextProjectId) => {
          log.selectedProjectIds.push(nextProjectId);
          setProjectIdState(nextProjectId);
        },
      }),
      createElement("button", { type: "button" }, "Outside"),
    );
  }

  return {
    log,
    user: userEvent.setup(),
    ...render(createElement(Harness)),
  };
}

test("create failure only clears pending and preserves the draft source", () => {
  const createState = projectSwitcherReducer(initialProjectSwitcherState, {
    type: "enterManualCreate",
  });
  const manualDraftState = projectSwitcherReducer(createState, {
    name: "First Project",
    type: "setCreateName",
  });
  const pendingManualState = projectSwitcherReducer(manualDraftState, {
    type: "beginCreatePending",
  });

  assert.deepEqual(
    projectSwitcherReducer(pendingManualState, {
      type: "finishCreatePending",
    }),
    {
      name: "First Project",
      pending: false,
      source: "manual",
      type: "create",
    },
  );

  const requiredState = projectSwitcherReducer(
    initialProjectSwitcherStateForRequirement(true),
    {
      name: "First Project",
      type: "setCreateName",
    },
  );
  const pendingRequiredState = projectSwitcherReducer(requiredState, {
    type: "beginCreatePending",
  });

  assert.deepEqual(pendingRequiredState, {
    name: "First Project",
    pending: true,
    source: "required",
    type: "create",
  });
  assert.deepEqual(
    projectSwitcherReducer(pendingRequiredState, {
      type: "finishCreatePending",
    }),
    {
      name: "First Project",
      pending: false,
      source: "required",
      type: "create",
    },
  );
});

test("create completion exits create mode without required-create reconciliation", () => {
  const requiredState = initialProjectSwitcherStateForRequirement(true);
  const pendingRequiredState = projectSwitcherReducer(requiredState, {
    type: "beginCreatePending",
  });

  assert.deepEqual(
    projectSwitcherReducer(pendingRequiredState, {
      type: "completeCreate",
    }),
    initialProjectSwitcherState,
  );
});

test("manual and required create modes have explicit cancel behavior", () => {
  const createState = projectSwitcherReducer(initialProjectSwitcherState, {
    type: "enterManualCreate",
  });
  const draftState = projectSwitcherReducer(createState, {
    name: "Temporary Project",
    type: "setCreateName",
  });

  assert.deepEqual(draftState, {
    name: "Temporary Project",
    pending: false,
    source: "manual",
    type: "create",
  });
  assert.deepEqual(
    projectSwitcherReducer(draftState, { type: "cancelEditableMode" }),
    initialProjectSwitcherState,
  );

  const requiredState = projectSwitcherReducer(
    initialProjectSwitcherStateForRequirement(true),
    {
      name: "Temporary Project",
      type: "setCreateName",
    },
  );

  assert.deepEqual(requiredState, {
    name: "Temporary Project",
    pending: false,
    source: "required",
    type: "create",
  });
  assert.deepEqual(
    projectSwitcherReducer(requiredState, { type: "cancelEditableMode" }),
    requiredState,
  );
});

test("explicit workspace boundaries own required-create entry and release", () => {
  const manualCreateState = projectSwitcherReducer(initialProjectSwitcherState, {
    type: "enterManualCreate",
  });
  const manualDraftState = projectSwitcherReducer(manualCreateState, {
    name: "Draft Project",
    type: "setCreateName",
  });
  const pendingManualDraftState = projectSwitcherReducer(manualDraftState, {
    type: "beginCreatePending",
  });

  assert.deepEqual(
    projectSwitcherReducer(pendingManualDraftState, {
      type: "enterRequiredCreateFromLoadedEmptyWorkspace",
    }),
    pendingManualDraftState,
  );

  const requiredCreateState = projectSwitcherReducer(
    initialProjectSwitcherState,
    {
      type: "enterRequiredCreateFromLoadedEmptyWorkspace",
    },
  );
  assert.deepEqual(requiredCreateState, {
    name: "",
    pending: false,
    source: "required",
    type: "create",
  });
  assert.deepEqual(
    projectSwitcherReducer(requiredCreateState, {
      type: "acceptExternalProjectArrival",
    }),
    initialProjectSwitcherState,
  );

  const deleteState = projectSwitcherReducer(initialProjectSwitcherState, {
    project: { id: alpha.id, name: alpha.name },
    type: "showDelete",
  });
  const pendingDeleteState = projectSwitcherReducer(deleteState, {
    type: "beginDeletePending",
  });
  assert.deepEqual(
    projectSwitcherReducer(pendingDeleteState, {
      type: "enterRequiredCreateFromLoadedEmptyWorkspace",
    }),
    pendingDeleteState,
  );
});

test("terminal mutation transitions own required-create entry", () => {
  const requiredCreateState = {
    name: "",
    pending: false,
    source: "required",
    type: "create",
  } as const;

  const renameState = projectSwitcherReducer(initialProjectSwitcherState, {
    project: { id: alpha.id, name: alpha.name },
    type: "showRename",
  });
  assert.deepEqual(
    projectSwitcherReducer(renameState, { type: "completeRename" }),
    initialProjectSwitcherState,
  );

  const deleteState = projectSwitcherReducer(initialProjectSwitcherState, {
    project: { id: alpha.id, name: alpha.name },
    type: "showDelete",
  });
  assert.deepEqual(
    projectSwitcherReducer(deleteState, {
      type: "completeDelete",
      workspaceRequiresProject: false,
    }),
    initialProjectSwitcherState,
  );
  assert.deepEqual(
    projectSwitcherReducer(deleteState, {
      type: "completeDelete",
      workspaceRequiresProject: true,
    }),
    requiredCreateState,
  );
});

test("workspace snapshot enters required create when loading resolves empty", async () => {
  const props = {
    activeProject: null,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: true,
    projectId: "",
    projects: [],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));

  assert.equal(view.queryByPlaceholderText("Project name"), null);

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      loading: false,
    }),
  );

  await waitFor(() => {
    assert.ok(projectNameInput(view.getByLabelText("Current Project")));
  });
  assert.equal(view.queryByRole("button", { name: "Cancel" }), null);
});

test("required create exits when the workspace receives a project", async () => {
  const props = {
    activeProject: null,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: false,
    projectId: "",
    projects: [],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));

  assert.ok(projectNameInput(view.getByLabelText("Current Project")));

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      activeProject: alpha,
      projectId: alpha.id,
      projects: [alpha],
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("required create cannot be canceled and creates the first project", async () => {
  const view = renderProjectSwitcherHarness({ initialProjects: [] });
  const input = projectNameInput(view.getByLabelText("Current Project"));

  assert.equal(input, document.activeElement);
  assert.equal(view.queryByRole("button", { name: "Cancel" }), null);

  await view.user.keyboard("[Escape]");
  assert.equal(projectNameInput(view.getByLabelText("Current Project")), input);

  await view.user.type(input, "First Project");
  await view.user.click(view.getByRole("button", { name: "Create project" }));

  await waitFor(() => {
    assert.deepEqual(view.log.createdNames, ["First Project"]);
  });
  await waitFor(() => {
    assert.ok(
      view.getByRole("button", { name: "Rename project First Project" }),
    );
  });
  assert.equal(view.queryByPlaceholderText("Project name"), null);
});

test("manual create can be canceled without creating a project", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(view.getByRole("button", { name: "New project" }));
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.type(input, "Temporary Project");
  await view.user.click(view.getByRole("button", { name: "Cancel" }));

  assert.deepEqual(view.log.createdNames, []);
  assert.equal(view.queryByPlaceholderText("Project name"), null);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("manual create escape returns to project selection", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(view.getByRole("button", { name: "New project" }));
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.type(input, "Temporary Project");
  await view.user.keyboard("[Escape]");

  assert.equal(view.queryByPlaceholderText("Project name"), null);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("manual create invokes createProject with the trimmed name", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(view.getByRole("button", { name: "New project" }));
  await view.user.type(
    projectNameInput(view.getByLabelText("Current Project")),
    "  Created Project  ",
  );
  await view.user.click(view.getByRole("button", { name: "Create project" }));

  await waitFor(() => {
    assert.deepEqual(view.log.createdNames, ["Created Project"]);
  });
  assert.ok(
    view.getByRole("button", { name: "Rename project Created Project" }),
  );
});

test("whitespace-only create submit does not call createProject", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(view.getByRole("button", { name: "New project" }));
  await view.user.type(
    projectNameInput(view.getByLabelText("Current Project")),
    "   ",
  );
  const createButton = view.getByRole("button", { name: "Create project" });
  assert.ok(createButton instanceof HTMLButtonElement);
  assert.equal(createButton.disabled, true);

  await view.user.keyboard("[Enter]");

  assert.deepEqual(view.log.createdNames, []);
  assert.ok(projectNameInput(view.getByLabelText("Current Project")));
});

test("project selection invokes setProjectId with the selected project id", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha, beta],
  });

  await view.user.selectOptions(view.getByLabelText("Switch project"), beta.id);

  assert.deepEqual(view.log.selectedProjectIds, [beta.id]);
  assert.ok(view.getByRole("button", { name: "Rename project Beta" }));
});

test("rename enter invokes renameProject with the active project id and draft", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha, beta],
  });

  await view.user.click(
    view.getByRole("button", { name: "Rename project Alpha" }),
  );
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.clear(input);
  await view.user.type(input, "Alpha Updated");
  await view.user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(view.log.renamedProjects, [
      { id: alpha.id, name: "Alpha Updated" },
    ]);
  });
  assert.ok(view.getByRole("button", { name: "Rename project Alpha Updated" }));
});

test("rename blur saves once and escape cancels without saving", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(
    view.getByRole("button", { name: "Rename project Alpha" }),
  );
  const blurInput = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.clear(blurInput);
  await view.user.type(blurInput, "Blur Saved");
  await view.user.click(view.getByRole("button", { name: "Outside" }));

  await waitFor(() => {
    assert.deepEqual(view.log.renamedProjects, [
      { id: alpha.id, name: "Blur Saved" },
    ]);
  });

  await view.user.click(
    view.getByRole("button", { name: "Rename project Blur Saved" }),
  );
  const escapeInput = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.clear(escapeInput);
  await view.user.type(escapeInput, "Escape Cancel");
  await view.user.keyboard("[Escape]");

  assert.deepEqual(view.log.renamedProjects, [
    { id: alpha.id, name: "Blur Saved" },
  ]);
  assert.ok(view.getByRole("button", { name: "Rename project Blur Saved" }));
});

test("rename failure followed by blur is not swallowed", async () => {
  const renameCalls: Array<{ id: string; name: string }> = [];
  const props = {
    activeProject: alpha,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) => {
      renameCalls.push({ id: projectId, name });
      if (renameCalls.length === 1) {
        throw new Error("Rename failed");
      }
      return projectFixture(projectId, name);
    },
    setProjectId: () => {},
  };
  const view = render(
    createElement(
      Fragment,
      null,
      createElement(ProjectSwitcher, props),
      createElement("button", { type: "button" }, "Outside"),
    ),
  );

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Rename project Alpha" }));
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await userEvent.setup().clear(input);
  await userEvent.setup().type(input, "Retry Rename");
  await userEvent.setup().keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [{ id: alpha.id, name: "Retry Rename" }]);
  });
  assert.equal(
    projectNameInput(view.getByLabelText("Current Project")).value,
    "Retry Rename",
  );

  await userEvent.setup().click(view.getByRole("button", { name: "Outside" }));

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { id: alpha.id, name: "Retry Rename" },
      { id: alpha.id, name: "Retry Rename" },
    ]);
  });
  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
});

test("normalized unchanged rename submit exits without backend call or stale blur state", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(
    view.getByRole("button", { name: "Rename project Alpha" }),
  );
  const unchangedInput = projectNameInput(
    view.getByLabelText("Current Project"),
  );
  await view.user.clear(unchangedInput);
  await view.user.type(unchangedInput, "  Alpha  ");
  await view.user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
  assert.deepEqual(view.log.renamedProjects, []);

  await view.user.click(
    view.getByRole("button", { name: "Rename project Alpha" }),
  );
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.clear(input);
  await view.user.type(input, "After Unchanged");
  await view.user.click(view.getByRole("button", { name: "Outside" }));

  await waitFor(() => {
    assert.deepEqual(view.log.renamedProjects, [
      { id: alpha.id, name: "After Unchanged" },
    ]);
  });
});

test("whitespace-only rename submit exits without backend call", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(
    view.getByRole("button", { name: "Rename project Alpha" }),
  );
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await view.user.clear(input);
  await view.user.type(input, "   ");
  await view.user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
  assert.deepEqual(view.log.renamedProjects, []);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("rename draft syncs when the active project name changes", async () => {
  let activeProject = alpha;
  const props = {
    activeProject,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: false,
    projectId: alpha.id,
    projects: [activeProject],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Rename project Alpha" }));
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await userEvent.setup().clear(input);
  await userEvent.setup().type(input, "Dirty Draft");

  activeProject = projectFixture(alpha.id, "Alpha From Server");
  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      activeProject,
      projects: [activeProject],
    }),
  );

  await waitFor(() => {
    assert.equal(
      projectNameInput(view.getByLabelText("Current Project")).value,
      "Alpha From Server",
    );
  });
});

test("rename exits when the active project id changes", async () => {
  const props = {
    activeProject: alpha,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: false,
    projectId: alpha.id,
    projects: [alpha, beta],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Rename project Alpha" }));
  assert.ok(view.getByPlaceholderText("Project name"));

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      activeProject: beta,
      projectId: beta.id,
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
  assert.ok(view.getByRole("button", { name: "Rename project Beta" }));
});

test("rename exits when the active project disappears", async () => {
  const props = {
    activeProject: alpha as ProjectRead | null,
    createProject: async (name: string) => projectFixture("created", name),
    deleteProject: async () => {},
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Rename project Alpha" }));
  assert.ok(view.getByPlaceholderText("Project name"));

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      activeProject: null,
      projectId: "",
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });
  assert.ok(view.getByRole("button", { name: "Rename project" }));
});

test("delete cancel preserves the project and confirm invokes deleteProject", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha, beta],
  });

  await view.user.click(view.getByRole("button", { name: "Delete project" }));
  assert.match(view.getByRole("dialog").textContent ?? "", /Alpha/);
  await view.user.click(view.getByRole("button", { name: "Cancel" }));

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });
  assert.deepEqual(view.log.deletedProjectIds, []);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));

  await view.user.click(view.getByRole("button", { name: "Delete project" }));
  await view.user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(view.log.deletedProjectIds, [alpha.id]);
  });
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });
  assert.ok(view.getByRole("button", { name: "Rename project Beta" }));
});

test("deleting the only project enforces required create after delete exits", async () => {
  const view = renderProjectSwitcherHarness({
    initialProjectId: alpha.id,
    initialProjects: [alpha],
  });

  await view.user.click(view.getByRole("button", { name: "Delete project" }));
  await view.user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(view.log.deletedProjectIds, [alpha.id]);
  });
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });

  assert.ok(projectNameInput(view.getByLabelText("Current Project")));
  assert.ok(view.getByRole("button", { name: "Create project" }));
  assert.equal(view.queryByRole("button", { name: "Cancel" }), null);
});

test("delete completion requirement uses the latest workspace snapshot", () => {
  assert.equal(projectDeletionLeavesWorkspaceEmpty([alpha], alpha.id), true);
  assert.equal(projectDeletionLeavesWorkspaceEmpty([], alpha.id), true);
  assert.equal(
    projectDeletionLeavesWorkspaceEmpty([alpha, beta], alpha.id),
    false,
  );
  assert.equal(projectDeletionLeavesWorkspaceEmpty([beta], alpha.id), false);
});

test("pending delete enters required create only from delete completion", () => {
  const deleteState = projectSwitcherReducer(initialProjectSwitcherState, {
    project: { id: alpha.id, name: alpha.name },
    type: "showDelete",
  });
  const pendingDeleteState = projectSwitcherReducer(deleteState, {
    type: "beginDeletePending",
  });
  const requiredCreateState = {
    name: "",
    pending: false,
    source: "required",
    type: "create",
  } as const;

  assert.deepEqual(
    projectSwitcherReducer(pendingDeleteState, {
      type: "finishMutationPending",
    }),
    deleteState,
  );
  assert.deepEqual(
    projectSwitcherReducer(pendingDeleteState, {
      type: "completeDelete",
      workspaceRequiresProject: true,
    }),
    requiredCreateState,
  );
  assert.deepEqual(
    projectSwitcherReducer(requiredCreateState, {
      type: "finishMutationPending",
    }),
    requiredCreateState,
  );
});
