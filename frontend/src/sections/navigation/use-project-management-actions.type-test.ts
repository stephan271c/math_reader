import type { useProjectManagementActions } from "./use-project-management-actions";

type Assert<T extends true> = T;

declare const projectManagementActions: ReturnType<
  typeof useProjectManagementActions
>;

type _DeleteDialogDoesNotExposeStartDelete = Assert<
  "startDelete" extends keyof typeof projectManagementActions.deleteDialog
    ? false
    : true
>;

projectManagementActions.requestDelete({
  id: "project-1",
  name: "Project 1",
});
projectManagementActions.deleteDialog.confirmDelete();

// @ts-expect-error delete initiation is only available through requestDelete.
projectManagementActions.deleteDialog.startDelete({
  id: "project-1",
  name: "Project 1",
});

export {};
