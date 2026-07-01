import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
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

test("stale create failure from previous api scope does not toast", async () => {
  const createDeferredProject = createDeferred<ProjectRead>();
  const createdNames: string[] = [];
  const props = {
    activeProject: alpha,
    apiUrl: "http://api-a.test",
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
  const view = render(createElement(ProjectSwitcher, props));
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
      apiUrl: "http://api-b.test",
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

test("stale rename failure from previous project scope does not toast", async () => {
  const renameDeferredProject = createDeferred<ProjectRead>();
  const renameCalls: Array<{ id: string; name: string }> = [];
  const props = {
    activeProject: alpha,
    apiUrl: "http://api.test",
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
  const view = render(createElement(ProjectSwitcher, props));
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
      activeProject: beta,
      projectId: beta.id,
      projects: [alpha, beta],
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
  assert.ok(view.getByRole("button", { name: "Rename project Beta" }));
});

test("delete success still toasts when cache removes project before promise settles", async () => {
  const deleteDeferred = createDeferred<void>();
  const deleteCalls: string[] = [];
  const props = {
    activeProject: alpha,
    apiUrl: "http://api.test",
    createAndSelectProject: async (name: string) =>
      projectFixture("created", name),
    deleteProject: async (projectId: string) => {
      deleteCalls.push(projectId);
      await deleteDeferred.promise;
    },
    ...idleProjectMutationState,
    loading: false,
    projectId: alpha.id,
    projects: [alpha, beta],
    renameProject: async (projectId: string, name: string) =>
      projectFixture(projectId, name),
    setProjectId: () => {},
  };
  const toastCount = toast.getToasts().length;
  const view = render(createElement(ProjectSwitcher, props));
  const user = userEvent.setup();

  await user.click(view.getByRole("button", { name: "Delete project" }));
  await user.click(view.getByRole("button", { name: "Delete" }));
  assert.deepEqual(deleteCalls, [alpha.id]);

  view.rerender(
    createElement(ProjectSwitcher, {
      ...props,
      activeProject: beta,
      projectId: beta.id,
      projects: [beta],
    }),
  );

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
  });

  await act(async () => {
    deleteDeferred.resolve();
    await deleteDeferred.promise;
  });

  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(toast.getToasts().at(-1)?.title, "Project deleted");
});

test("stale delete completion from previous api scope does not affect current dialog", async () => {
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
      apiUrl: "http://api-a.test",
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
    const view = render(createElement(ProjectSwitcher, props));
    const user = userEvent.setup();

    await user.click(view.getByRole("button", { name: "Delete project" }));
    await user.click(view.getByRole("button", { name: "Delete" }));
    assert.deepEqual(deleteCalls, [alpha.id]);

    view.rerender(
      createElement(ProjectSwitcher, {
        ...props,
        activeProject: beta,
        apiUrl: "http://api-b.test",
        projectId: beta.id,
        projects: [beta],
      }),
    );

    await waitFor(() => {
      assert.equal(view.queryByRole("dialog"), null);
    });
    await user.click(view.getByRole("button", { name: "Delete project" }));
    assert.match(view.getByRole("dialog").textContent ?? "", /Beta/);

    await act(async () => {
      settleDelete();
      await deletePromise.catch(() => {});
    });

    assert.equal(toast.getToasts().length, toastCount);
    assert.match(view.getByRole("dialog").textContent ?? "", /Beta/);
    view.unmount();
  }
});
