"use client";

import { useCallback, useMemo, useRef } from "react";
import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  createProject as createProjectRequest,
  deleteProject as deleteProjectRequest,
  updateProjectName,
  type ProjectRead,
} from "@/lib/backend-api";
import { removeDeletedProjectFromCache } from "@/lib/destructive-query-cache";
import { queryKeys } from "@/lib/query-keys";
import { projectsQueryOptions } from "@/lib/workspace-query-options";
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
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}

interface UseProjectMutationsOptions {
  activeProjectId: string;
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
  retireRunsForProject: (scope: { apiUrl: string; projectId: string }) => void;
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
  activeProjectId,
  apiUrl,
  completeProjectDelete,
  completeProjectSelection,
  removeProjectWorkspace,
  retireRunsForProject,
}: UseProjectMutationsOptions): ProjectMutations {
  const queryClient = useQueryClient();
  const admittedRequestsRef = useRef(new Map<string, Promise<unknown>>());

  const { mutateAsync: mutateCreateProject } = useMutation<
    ProjectRead,
    Error,
    ProjectCreateMutationVariables
  >({
    mutationKey: projectMutationKeys.create,
    mutationFn: async (variables) => {
      if (variables.kind === "create") {
        return createProjectRequest(variables.apiUrl, variables.name);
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
        return await createProjectRequest(variables.apiUrl, variables.name);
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
      updateProjectName(variables.apiUrl, variables.projectId, variables.name),
    onSuccess: (project, variables) => {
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
    },
  });

  const { mutateAsync: mutateDeleteProject } = useMutation<
    void,
    Error,
    ProjectDeleteMutationVariables
  >({
    mutationKey: projectMutationKeys.delete,
    mutationFn: async (variables) => {
      retireRunsForProject({
        apiUrl: variables.apiUrl,
        projectId: variables.projectId,
      });
      await deleteProjectRequest(variables.apiUrl, variables.projectId);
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
      return await admitRequest(
        `rename\u0000${variables.apiUrl}\u0000${variables.projectId}\u0000${variables.name}`,
        () => mutateRenameProject(variables),
      );
    },
    [admitRequest, apiUrl, mutateRenameProject],
  );

  const deleteProject = useCallback(
    (projectId: string, options?: ProjectDeleteMutationOptions) => {
      return admitRequest(`delete\u0000${apiUrl}\u0000${projectId}`, () =>
        mutateDeleteProject({
          apiUrl,
          deleteCapture: options?.captureDelete?.() ?? null,
          projectId,
        }),
      );
    },
    [admitRequest, apiUrl, mutateDeleteProject],
  );

  const refreshProjectDocuments = useCallback(
    (projectIdOverride?: string) => {
      const targetProjectId = projectIdOverride ?? activeProjectId;
      if (!targetProjectId) return;
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, targetProjectId),
      });
    },
    [activeProjectId, apiUrl, queryClient],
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
  const pendingCreateKinds = useMemo(
    () =>
      pendingCreateVariables.flatMap((variables) =>
        variables?.apiUrl === apiUrl ? [variables.kind] : [],
      ),
    [apiUrl, pendingCreateVariables],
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
      isCreatingProject: pendingCreateKinds.some((kind) => kind !== null),
      isDeletingProject,
      isRenamingProject,
      refreshProjectDocuments,
      renameProject,
    }),
    [
      createProject,
      deleteProject,
      ensureProjectByName,
      isDeletingProject,
      isRenamingProject,
      pendingCreateKinds,
      refreshProjectDocuments,
      renameProject,
    ],
  );
}
