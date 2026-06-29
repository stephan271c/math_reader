import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, Fragment, useEffect, useRef, useState } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast } from "sonner";

import { ProjectSwitcher } from "./project-switcher";
import type { ProjectRead } from "@/lib/backend-api";

const alpha = projectFixture("project-alpha", "Alpha");
const beta = projectFixture("project-beta", "Beta");
const idleProjectMutationState = {
  isCreatingProject: false,
  isDeletingProject: false,
  isRenamingProject: false,
};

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

function createDeferred<T>() {
  let resolve: (value: T | PromiseLike<T>) => void = () => undefined;
  let reject: (reason?: unknown) => void = () => undefined;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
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
        createAndSelectProject: async (name) => {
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
        ...idleProjectMutationState,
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

test("workspace snapshot enters required create when loading resolves empty", async () => {
  const props = {
    activeProject: null,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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

test("manual create invokes createAndSelectProject with the trimmed name", async () => {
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

test("whitespace-only create submit does not call createAndSelectProject", async () => {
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

test("create pending UI follows provider mutation state", async () => {
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));
  const user = userEvent.setup();

  await user.click(view.getByRole("button", { name: "New project" }));
  await user.type(
    projectNameInput(view.getByLabelText("Current Project")),
    "A",
  );

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      isCreatingProject: true,
    }),
  );

  const input = projectNameInput(view.getByLabelText("Current Project"));
  const createButton = view.getByRole("button", { name: "Create project" });
  assert.equal(input.disabled, true);
  assert.ok(createButton instanceof HTMLButtonElement);
  assert.equal(createButton.disabled, true);
});

test("rename pending UI follows provider mutation state", async () => {
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const view = render(createElement(ProjectSwitcher, props));
  const user = userEvent.setup();

  await user.click(view.getByRole("button", { name: "Rename project Alpha" }));

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      isRenamingProject: true,
    }),
  );

  assert.equal(
    projectNameInput(view.getByLabelText("Current Project")).disabled,
    true,
  );
});

test("delete pending UI follows provider mutation state", () => {
  const view = render(
    createElement(ProjectSwitcher, {
      activeProject: alpha,
      createAndSelectProject: async (name: string) =>
        projectFixture("created", name),
      deleteProject: async () => {},
      ...idleProjectMutationState,
      isDeletingProject: true,
      loading: false,
      projectId: alpha.id,
      projects: [alpha],
      renameProject: async (projectId: string, name: string) =>
        projectFixture(projectId, name),
      setProjectId: () => {},
    }),
  );

  const newProjectButton = view.getByRole("button", { name: "New project" });
  const deleteButton = view.getByRole("button", { name: "Delete project" });
  const select = view.getByLabelText("Switch project");
  assert.ok(newProjectButton instanceof HTMLButtonElement);
  assert.ok(deleteButton instanceof HTMLButtonElement);
  assert.ok(select instanceof HTMLSelectElement);
  assert.equal(newProjectButton.disabled, true);
  assert.equal(deleteButton.disabled, true);
  assert.equal(select.disabled, true);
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

test("rename failure followed by blur is not swallowed", async (t) => {
  const renameCalls: Array<{ id: string; name: string }> = [];
  const originalConsoleError = console.error;
  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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

test("rename draft is preserved when the active project name changes", async () => {
  let activeProject = alpha;
  const props = {
    activeProject,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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
      "Dirty Draft",
    );
  });
});

test("rename exits when the active project id changes", async () => {
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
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

test("backend scope remount suppresses stale create failure UI", async () => {
  const createDeferredProject = createDeferred<ProjectRead>();
  const createdNames: string[] = [];
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) => {
      createdNames.push(name);
      return createDeferredProject.promise;
    },
    deleteProject: async () => {},
    ...idleProjectMutationState,
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const toastCount = toast.getToasts().length;
  const view = render(
    createElement(ProjectSwitcher, { ...props, key: "api-a" }),
  );
  const user = userEvent.setup();

  await user.click(view.getByRole("button", { name: "New project" }));
  await user.type(
    projectNameInput(view.getByLabelText("Current Project")),
    "Stale Create",
  );
  await user.click(view.getByRole("button", { name: "Create project" }));
  assert.deepEqual(createdNames, ["Stale Create"]);

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      key: "api-b",
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });

  await act(async () => {
    createDeferredProject.reject(new Error("Create failed"));
    await createDeferredProject.promise.catch(() => {});
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("backend scope remount suppresses stale rename failure UI", async () => {
  const renameDeferredProject = createDeferred<ProjectRead>();
  const renameCalls: Array<{ id: string; name: string }> = [];
  const props = {
    activeProject: alpha,
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async () => {},
    ...idleProjectMutationState,
    loading: false,
    projectId: alpha.id,
    projects: [alpha],
    renameProject: async (projectId: string, name: string) => {
      renameCalls.push({ id: projectId, name });
      return renameDeferredProject.promise;
    },
    setProjectId: () => {},
  };
  const toastCount = toast.getToasts().length;
  const view = render(
    createElement(ProjectSwitcher, { ...props, key: "api-a" }),
  );
  const user = userEvent.setup();

  await user.click(view.getByRole("button", { name: "Rename project Alpha" }));
  const input = projectNameInput(view.getByLabelText("Current Project"));
  await user.clear(input);
  await user.type(input, "Stale Rename");
  await user.keyboard("[Enter]");
  assert.deepEqual(renameCalls, [{ id: alpha.id, name: "Stale Rename" }]);

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      key: "api-b",
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByPlaceholderText("Project name"), null);
  });

  await act(async () => {
    renameDeferredProject.reject(new Error("Rename failed"));
    await renameDeferredProject.promise.catch(() => {});
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
});

test("backend scope remount suppresses stale pending delete UI", async () => {
  for (const outcome of ["resolve", "reject"] as const) {
    let settleDelete: () => void = () => undefined;
    const deletePromise = new Promise<void>((resolve, reject) => {
      settleDelete = () => {
        if (outcome === "resolve") {
          resolve();
          return;
        }
        reject(new Error("Delete failed"));
      };
    });
    const deleteCalls: string[] = [];
    const props = {
      activeProject: alpha,
      createAndSelectProject: async (name: string) =>
        projectFixture("created", name),
      deleteProject: async (projectId: string) => {
        deleteCalls.push(projectId);
        await deletePromise;
      },
      ...idleProjectMutationState,
      loading: false,
      projectId: alpha.id,
      projects: [alpha],
      renameProject: async (projectId: string, name: string) =>
        projectFixture(projectId, name),
      setProjectId: () => {},
    };
    const toastCount = toast.getToasts().length;
    const view = render(
      createElement(ProjectSwitcher, { ...props, key: "api-a" }),
    );
    const user = userEvent.setup();

    await user.click(view.getByRole("button", { name: "Delete project" }));
    await user.click(view.getByRole("button", { name: "Delete" }));
    assert.deepEqual(deleteCalls, [alpha.id]);

    view.rerender(
      createElement(ProjectSwitcher, {
        ...props,
        key: "api-b",
      }),
    );

    await waitFor(() => {
      assert.equal(view.queryByRole("dialog"), null);
    });

    await act(async () => {
      settleDelete();
      await deletePromise.catch(() => {});
    });

    assert.equal(toast.getToasts().length, toastCount);
    await waitFor(() => {
      assert.equal(view.queryByPlaceholderText("Project name"), null);
    });
    assert.ok(view.getByRole("button", { name: "Rename project Alpha" }));
    view.unmount();
  }
});
