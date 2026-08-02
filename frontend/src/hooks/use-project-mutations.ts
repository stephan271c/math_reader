"use client";

import { useCallback, useMemo, useRef } from "react";
import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";

import { isApiErrorCode } from "@/lib/api/errors";
import type { ProjectRead } from "@/lib/api/backend";
import {
  createProject as createProjectRequest,
  deleteProject as deleteProjectRequest,
  updateProject,
} from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import { removeDeletedProjectFromCache } from "@/lib/chat/threads/destructive-cache";
import { queryKeys } from "@/lib/query-keys";
import { projectsQueryOptions } from "@/lib/workspace/query-options";
import type {
  ProjectDeleteCapture,
  ProjectSelectionCapture,
} from "@/sections/workspace/workspace-navigation-coordinator";
import {
  isProjectCreateMutationVariables,
  isProjectDeleteMutationVariables,
  isProjectRenameMutationVariables,
  projectMutationKeys,
  type ProjectCreateMutationVariables,
  type ProjectDeleteMutationVariables,
  type ProjectRenameMutationVariables,
} from "./project-mutation-contracts";

export interface ProjectMutationOptions {
  apiUrl?: string;
  captureSelection?: () => ProjectSelectionCapture | null;
}

export interface ProjectDeleteMutationOptions {
  afterDeleteConfirmed?: () => void;
  captureDelete?: () => ProjectDeleteCapture;
}

export interface ProjectMutations {
  createProject: (
    name: string,
    options?: ProjectMutationOptions,
  ) => Promise<ProjectRead>;
  deleteProject: (
    projectId: string,
    options?: ProjectDeleteMutationOptions,
  ) => Promise<void>;
  ensureProjectByName: (
    name: string,
    options?: ProjectMutationOptions,
  ) => Promise<ProjectRead>;
  isCreatingProject: boolean;
  isDeletingProject: (projectId: string) => boolean;
  isRenamingProject: (projectId: string) => boolean;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}

interface UseProjectMutationsOptions {
  apiUrl: string;
  completeProjectDelete?: (input: {
    capture: ProjectDeleteCapture;
    fallbackProjectId: string | null;
  }) => Promise<void>;
  completeProjectSelection?: (
    project: ProjectRead,
    capture: ProjectSelectionCapture,
  ) => Promise<void>;
  removeProjectWorkspace?: (projectId: string) => void;
}

export function normalizeProjectName(name: string): string {
  const trimmedName = name.trim();
  if (!trimmedName) {
    throw new Error("Project name is required.");
  }
  return trimmedName;
}

export function findProjectByName(
  projects: ProjectRead[],
  name: string,
): ProjectRead | null {
  return projects.find((project) => project.name === name) ?? null;
}

function projectAtTop(
  projects: ProjectRead[] | undefined,
  project: ProjectRead,
): ProjectRead[] {
  return [
    project,
    ...(projects ?? []).filter((item) => item.id !== project.id),
  ];
}

function replaceProjectInList(
  projects: ProjectRead[],
  project: ProjectRead,
): ProjectRead[] {
  return projects.map((item) => (item.id === project.id ? project : item));
}

function removeProjectFromList(
  projects: ProjectRead[] | undefined,
  projectId: string,
): ProjectRead[] | undefined {
  if (!projects) {
    return undefined;
  }
  return projects.filter((project) => project.id !== projectId);
}

export function useProjectMutations({
  apiUrl,
  completeProjectDelete,
  completeProjectSelection,
  removeProjectWorkspace,
}: UseProjectMutationsOptions): ProjectMutations {
  const queryClient = useQueryClient();
  const admittedRequestsRef = useRef(new Map<string, Promise<unknown>>());
  const renameTailsRef = useRef(new Map<string, Promise<void>>());

  const { mutateAsync: mutateCreateProject } = useMutation<
    ProjectRead,
    Error,
    ProjectCreateMutationVariables
  >({
    mutationKey: projectMutationKeys.create,
    mutationFn: async (variables) => {
      if (variables.kind === "create") {
        return responseData(
          createProjectRequest({
            body: { name: variables.name },
            client: backendClient(variables.apiUrl),
          }),
        );
      }

      const projectsKey = queryKeys.projects(variables.apiUrl);
      const cachedProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey);
      const projects =
        cachedProjects ??
        (await queryClient.ensureQueryData(
          projectsQueryOptions(variables.apiUrl),
        ));
      const existingProject = findProjectByName(projects, variables.name);
      if (existingProject) {
        return existingProject;
      }

      try {
        return await responseData(
          createProjectRequest({
            body: { name: variables.name },
            client: backendClient(variables.apiUrl),
          }),
        );
      } catch (error) {
        if (!isApiErrorCode(error, "project_name_conflict")) {
          throw error;
        }

        await queryClient.invalidateQueries({
          exact: true,
          queryKey: projectsKey,
        });
        const refreshedProjects = await queryClient.fetchQuery(
          projectsQueryOptions(variables.apiUrl),
        );
        const conflictingProject = findProjectByName(
          refreshedProjects,
          variables.name,
        );
        if (!conflictingProject) {
          throw error;
        }
        return conflictingProject;
      }
    },
    onSuccess: async (project, variables) => {
      queryClient.setQueryData<ProjectRead[]>(
        queryKeys.projects(variables.apiUrl),
        (projects) => projectAtTop(projects, project),
      );
      if (variables.selectionCapture) {
        await completeProjectSelection?.(project, variables.selectionCapture);
      }
    },
  });

  const { mutateAsync: mutateRenameProject } = useMutation<
    ProjectRead,
    Error,
    ProjectRenameMutationVariables
  >({
    mutationKey: projectMutationKeys.rename,
    mutationFn: (variables) =>
      responseData(
        updateProject({
          body: { name: variables.name },
          client: backendClient(variables.apiUrl),
          path: { project_id: variables.projectId },
        }),
      ),
  });

  const { mutateAsync: mutateDeleteProject } = useMutation<
    void,
    Error,
    ProjectDeleteMutationVariables
  >({
    mutationKey: projectMutationKeys.delete,
    mutationFn: async (variables) => {
      await deleteProjectRequest({
        client: backendClient(variables.apiUrl),
        path: { project_id: variables.projectId },
      });
      variables.afterDeleteConfirmed?.();
    },
    onSuccess: async (_result, variables) => {
      const projectsKey = queryKeys.projects(variables.apiUrl);
      const currentProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey);
      const remainingProjects = removeProjectFromList(
        currentProjects,
        variables.projectId,
      );
      if (remainingProjects) {
        queryClient.setQueryData<ProjectRead[]>(projectsKey, remainingProjects);
      }
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: projectsKey,
      });
      try {
        removeDeletedProjectFromCache(queryClient, {
          apiUrl: variables.apiUrl,
          projectId: variables.projectId,
        });
      } catch {
        // Backend delete succeeded; dependent cache cleanup is best-effort.
      }
      removeProjectWorkspace?.(variables.projectId);
      if (variables.deleteCapture) {
        await completeProjectDelete?.({
          capture: variables.deleteCapture,
          fallbackProjectId: remainingProjects?.[0]?.id ?? null,
        });
      }
    },
  });

  const admitRequest = useCallback(
    <T>(key: string, start: () => Promise<T>): Promise<T> => {
      const admitted = admittedRequestsRef.current.get(key);
      if (admitted) {
        return admitted as Promise<T>;
      }
      const request = start();
      admittedRequestsRef.current.set(key, request);
      const release = () => {
        if (admittedRequestsRef.current.get(key) === request) {
          admittedRequestsRef.current.delete(key);
        }
      };
      void request.then(release, release);
      return request;
    },
    [],
  );

  const createProject = useCallback(
    async (name: string, options?: ProjectMutationOptions) => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const normalizedName = normalizeProjectName(name);
      return await admitRequest(
        `create\u0000${requestApiUrl}\u0000${normalizedName}\u0000${options?.captureSelection ? "select" : "none"}`,
        () =>
          mutateCreateProject({
            apiUrl: requestApiUrl,
            kind: "create",
            name: normalizedName,
            selectionCapture: options?.captureSelection?.() ?? null,
          }),
      );
    },
    [admitRequest, apiUrl, mutateCreateProject],
  );

  const ensureProjectByName = useCallback(
    async (name: string, options?: ProjectMutationOptions) => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const normalizedName = normalizeProjectName(name);
      return await admitRequest(
        `ensure\u0000${requestApiUrl}\u0000${normalizedName}\u0000${options?.captureSelection ? "select" : "none"}`,
        () =>
          mutateCreateProject({
            apiUrl: requestApiUrl,
            kind: "ensure",
            name: normalizedName,
            selectionCapture: options?.captureSelection?.() ?? null,
          }),
      );
    },
    [admitRequest, apiUrl, mutateCreateProject],
  );

  const renameProject = useCallback(
    async (projectId: string, name: string) => {
      const variables: ProjectRenameMutationVariables = {
        apiUrl,
        name: normalizeProjectName(name),
        projectId,
      };
      const ownerKey = `${variables.apiUrl}\u0000${variables.projectId}`;
      const predecessor = renameTailsRef.current.get(ownerKey);
      const request = (predecessor ?? Promise.resolve()).then(async () => {
        const project = await mutateRenameProject(variables);
        const projectsKey = queryKeys.projects(variables.apiUrl);
        const currentProjects =
          queryClient.getQueryData<ProjectRead[]>(projectsKey);
        if (currentProjects === undefined) {
          void queryClient.invalidateQueries({
            exact: true,
            queryKey: projectsKey,
          });
        } else {
          queryClient.setQueryData<ProjectRead[]>(
            projectsKey,
            replaceProjectInList(currentProjects, project),
          );
        }
        return project;
      });
      const tail = request.then(
        () => undefined,
        () => undefined,
      );
      renameTailsRef.current.set(ownerKey, tail);
      void tail.then(() => {
        if (renameTailsRef.current.get(ownerKey) === tail) {
          renameTailsRef.current.delete(ownerKey);
        }
      });
      return await request;
    },
    [apiUrl, mutateRenameProject, queryClient],
  );

  const deleteProject = useCallback(
    (projectId: string, options?: ProjectDeleteMutationOptions) => {
      return admitRequest(`delete\u0000${apiUrl}\u0000${projectId}`, () =>
        mutateDeleteProject({
          afterDeleteConfirmed: options?.afterDeleteConfirmed,
          apiUrl,
          deleteCapture: options?.captureDelete?.() ?? null,
          projectId,
        }),
      );
    },
    [admitRequest, apiUrl, mutateDeleteProject],
  );

  const pendingCreateVariables =
    useMutationState<ProjectCreateMutationVariables | null>({
      filters: {
        mutationKey: projectMutationKeys.create,
        status: "pending",
      },
      select: (mutation) => {
        const variables = mutation.state.variables;
        return isProjectCreateMutationVariables(variables) ? variables : null;
      },
    });
  const pendingRenameVariables =
    useMutationState<ProjectRenameMutationVariables | null>({
      filters: {
        mutationKey: projectMutationKeys.rename,
        status: "pending",
      },
      select: (mutation) => {
        const variables = mutation.state.variables;
        return isProjectRenameMutationVariables(variables) ? variables : null;
      },
    });
  const pendingDeleteVariables =
    useMutationState<ProjectDeleteMutationVariables | null>({
      filters: {
        mutationKey: projectMutationKeys.delete,
        status: "pending",
      },
      select: (mutation) => {
        const variables = mutation.state.variables;
        return isProjectDeleteMutationVariables(variables) ? variables : null;
      },
    });
  const isCreatingProject = pendingCreateVariables.some(
    (variables) => variables?.apiUrl === apiUrl,
  );
  const renamingProjectIds = useMemo(
    () =>
      new Set(
        pendingRenameVariables.flatMap((variables) =>
          variables?.apiUrl === apiUrl ? [variables.projectId] : [],
        ),
      ),
    [apiUrl, pendingRenameVariables],
  );
  const deletingProjectIds = useMemo(
    () =>
      new Set(
        pendingDeleteVariables.flatMap((variables) =>
          variables?.apiUrl === apiUrl ? [variables.projectId] : [],
        ),
      ),
    [apiUrl, pendingDeleteVariables],
  );
  const isRenamingProject = useCallback(
    (projectId: string) => renamingProjectIds.has(projectId),
    [renamingProjectIds],
  );
  const isDeletingProject = useCallback(
    (projectId: string) => deletingProjectIds.has(projectId),
    [deletingProjectIds],
  );

  return useMemo<ProjectMutations>(
    () => ({
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject,
      isDeletingProject,
      isRenamingProject,
      renameProject,
    }),
    [
      createProject,
      deleteProject,
      ensureProjectByName,
      isDeletingProject,
      isCreatingProject,
      isRenamingProject,
      renameProject,
    ],
  );
}
