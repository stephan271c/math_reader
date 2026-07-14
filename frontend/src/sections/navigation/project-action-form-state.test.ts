import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { FormEvent } from "react";
import { act, renderHook } from "@testing-library/react";
import { toast } from "sonner";

import { ApiError } from "@/lib/api-errors";
import type { ProjectRead } from "@/lib/backend-api";
import { useCreateProjectDraft } from "./use-create-project-draft";
import { useProjectDeleteDialog } from "./use-project-delete-dialog";
import { useProjectRenameAction } from "./use-project-rename-action";

function createDeferred<T>() {
  let resolve: (value: T | PromiseLike<T>) => void = () => undefined;
  let reject: (reason?: unknown) => void = () => undefined;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

const project = { id: "project-1", name: "Project 1" };

test("project create draft closes declaratively and ignores stale API failure", async () => {
  const request = createDeferred<ProjectRead>();
  const toastCount = toast.getToasts().length;
  const hook = renderHook(
    ({ apiUrl }) =>
      useCreateProjectDraft({
        apiUrl,
        createAndSelectProject: () => request.promise,
        createPending: false,
        requiresProject: false,
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );

  act(() => {
    hook.result.current.openDraft();
    hook.result.current.setName("Created Project");
  });
  let submission: Promise<void> | undefined;
  act(() => {
    submission = hook.result.current.submit({
      preventDefault: () => undefined,
    } as FormEvent<HTMLFormElement>);
  });
  hook.rerender({ apiUrl: "http://api-b.test" });
  assert.equal(hook.result.current.showingCreate, false);
  assert.equal(hook.result.current.name, "");

  await act(async () => {
    request.reject(new Error("stale failure"));
    await submission;
  });
  assert.equal(toast.getToasts().length, toastCount);
});

test("project rename draft closes declaratively and ignores stale API failure", async () => {
  const request = createDeferred<ProjectRead>();
  const toastCount = toast.getToasts().length;
  const hook = renderHook(
    ({ apiUrl }) =>
      useProjectRenameAction({
        apiUrl,
        projectActions: {
          isRenamingProject: () => false,
          renameProject: () => request.promise,
        },
        projects: [project],
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );

  act(() => {
    hook.result.current.startRename(project);
    hook.result.current.setRenameName("Renamed Project");
  });
  act(() => hook.result.current.submitRename(project));
  hook.rerender({ apiUrl: "http://api-b.test" });
  assert.equal(hook.result.current.renamingProjectId, null);
  assert.equal(hook.result.current.renameName, "");

  await act(async () => {
    request.reject(new Error("stale failure"));
    await request.promise.catch(() => undefined);
  });
  assert.equal(toast.getToasts().length, toastCount);
});

test("project delete dialog closes declaratively and ignores stale success", async () => {
  const request = createDeferred<void>();
  const toastCount = toast.getToasts().length;
  const deletedProjects: string[] = [];
  const hook = renderHook(
    ({ apiUrl }) =>
      useProjectDeleteDialog({
        apiUrl,
        onDeleteSuccess: (deletedProject) => {
          deletedProjects.push(deletedProject.id);
        },
        projectActions: {
          deleteProject: () => request.promise,
          isDeletingProject: () => false,
        },
        projects: [project],
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );

  act(() => hook.result.current.startDelete(project));
  act(() => hook.result.current.confirmDelete());
  hook.rerender({ apiUrl: "http://api-b.test" });
  assert.equal(hook.result.current.pendingDeleteProject, null);

  await act(async () => {
    request.resolve();
    await request.promise;
  });
  assert.deepEqual(deletedProjects, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("project delete success closes once, toasts once, and reports the deleted project once", async () => {
  const request = createDeferred<void>();
  const toastCount = toast.getToasts().length;
  const deletedProjects: Array<typeof project> = [];
  let deleteCalls = 0;
  const hook = renderHook(() =>
    useProjectDeleteDialog({
      apiUrl: "http://api.test",
      onDeleteSuccess: (deletedProject) => {
        deletedProjects.push(deletedProject);
      },
      projectActions: {
        deleteProject: () => {
          deleteCalls += 1;
          return request.promise;
        },
        isDeletingProject: () => false,
      },
      projects: [project],
    }),
  );

  act(() => hook.result.current.startDelete(project));
  act(() => hook.result.current.confirmDelete());
  assert.equal(hook.result.current.pendingDeleteProject?.id, project.id);

  await act(async () => {
    request.resolve();
    await request.promise;
  });

  assert.equal(deleteCalls, 1);
  assert.equal(hook.result.current.pendingDeleteProject, null);
  assert.deepEqual(deletedProjects, [project]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  if ("dismiss" in toastEntry) return;
  assert.equal(toastEntry.title, "Project deleted");
  assert.equal(
    toastEntry.description,
    "The project and its project threads were removed.",
  );
});

test("active-run project delete conflict reports stop-first without orchestration", async (t) => {
  const request = createDeferred<void>();
  let deleteCalls = 0;
  t.mock.method(console, "error", () => undefined);
  const hook = renderHook(() =>
    useProjectDeleteDialog({
      apiUrl: "http://api.test",
      projectActions: {
        deleteProject: () => {
          deleteCalls += 1;
          return request.promise;
        },
        isDeletingProject: () => false,
      },
      projects: [project],
    }),
  );

  act(() => hook.result.current.startDelete(project));
  act(() => hook.result.current.confirmDelete());
  await act(async () => {
    request.reject(
      new ApiError("Thread is busy.", { code: "chat_turn_conflict" }),
    );
    await request.promise.catch(() => undefined);
  });

  assert.equal(deleteCalls, 1);
  assert.equal(hook.result.current.pendingDeleteProject?.id, project.id);
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  if ("dismiss" in toastEntry) return;
  assert.equal(toastEntry.title, "Could not delete project");
  assert.equal(
    toastEntry.description,
    "Stop generation before deleting this project.",
  );
});

test("project form drafts do not resurrect after an API round trip", () => {
  const createHook = renderHook(
    ({ apiUrl }) =>
      useCreateProjectDraft({
        apiUrl,
        createAndSelectProject: async () => project,
        createPending: false,
        requiresProject: false,
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );
  const renameHook = renderHook(
    ({ apiUrl }) =>
      useProjectRenameAction({
        apiUrl,
        projectActions: {
          isRenamingProject: () => false,
          renameProject: async () => project,
        },
        projects: [project],
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );
  const deleteHook = renderHook(
    ({ apiUrl }) =>
      useProjectDeleteDialog({
        apiUrl,
        projectActions: {
          deleteProject: async () => undefined,
          isDeletingProject: () => false,
        },
        projects: [project],
      }),
    { initialProps: { apiUrl: "http://api-a.test" } },
  );

  act(() => {
    createHook.result.current.openDraft();
    createHook.result.current.setName("Old draft");
    renameHook.result.current.startRename(project);
    deleteHook.result.current.startDelete(project);
  });
  createHook.rerender({ apiUrl: "http://api-b.test" });
  renameHook.rerender({ apiUrl: "http://api-b.test" });
  deleteHook.rerender({ apiUrl: "http://api-b.test" });
  createHook.rerender({ apiUrl: "http://api-a.test" });
  renameHook.rerender({ apiUrl: "http://api-a.test" });
  deleteHook.rerender({ apiUrl: "http://api-a.test" });

  assert.equal(createHook.result.current.showingCreate, false);
  assert.equal(createHook.result.current.name, "");
  assert.equal(renameHook.result.current.renamingProjectId, null);
  assert.equal(renameHook.result.current.renameName, "");
  assert.equal(deleteHook.result.current.pendingDeleteProject, null);
});

test("project create completion does not close a newer same-scope draft", async () => {
  const request = createDeferred<ProjectRead>();
  const hook = renderHook(() =>
    useCreateProjectDraft({
      apiUrl: "http://api.test",
      createAndSelectProject: () => request.promise,
      createPending: false,
      requiresProject: false,
    }),
  );

  act(() => {
    hook.result.current.openDraft();
    hook.result.current.setName("Submitted draft");
  });
  let submission: Promise<void> | undefined;
  act(() => {
    submission = hook.result.current.submit({
      preventDefault: () => undefined,
    } as FormEvent<HTMLFormElement>);
  });
  act(() => {
    hook.result.current.openDraft();
    hook.result.current.setName("Newer draft");
  });

  await act(async () => {
    request.resolve(project);
    await submission;
  });
  assert.equal(hook.result.current.showingCreate, true);
  assert.equal(hook.result.current.name, "Newer draft");
});

test("project rename failure does not toast over a newer same-target draft", async () => {
  const request = createDeferred<ProjectRead>();
  const toastCount = toast.getToasts().length;
  const hook = renderHook(() =>
    useProjectRenameAction({
      apiUrl: "http://api.test",
      projectActions: {
        isRenamingProject: () => false,
        renameProject: () => request.promise,
      },
      projects: [project],
    }),
  );

  act(() => {
    hook.result.current.startRename(project);
    hook.result.current.setRenameName("Submitted name");
  });
  act(() => hook.result.current.submitRename(project));
  act(() => {
    hook.result.current.startRename(project);
    hook.result.current.setRenameName("Newer name");
  });

  await act(async () => {
    request.reject(new Error("old failure"));
    await request.promise.catch(() => undefined);
  });
  assert.equal(hook.result.current.renamingProjectId, project.id);
  assert.equal(hook.result.current.renameName, "Newer name");
  assert.equal(toast.getToasts().length, toastCount);
});

test("project delete success does not affect a newer same-target dialog", async () => {
  const request = createDeferred<void>();
  const toastCount = toast.getToasts().length;
  const deletedProjects: string[] = [];
  const hook = renderHook(() =>
    useProjectDeleteDialog({
      apiUrl: "http://api.test",
      onDeleteSuccess: (deletedProject) => {
        deletedProjects.push(deletedProject.id);
      },
      projectActions: {
        deleteProject: () => request.promise,
        isDeletingProject: () => false,
      },
      projects: [project],
    }),
  );

  act(() => hook.result.current.startDelete(project));
  act(() => hook.result.current.confirmDelete());
  act(() => hook.result.current.startDelete(project));

  await act(async () => {
    request.resolve();
    await request.promise;
  });
  assert.equal(hook.result.current.pendingDeleteProject?.id, project.id);
  assert.deepEqual(deletedProjects, []);
  assert.equal(toast.getToasts().length, toastCount);
});
