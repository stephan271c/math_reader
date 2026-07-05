"use client";

import { useCallback, useMemo } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  createProject as createProjectRequest,
  deleteProject as deleteProjectRequest,
  updateProjectName,
  type ProjectRead,
} from "@/lib/backend-api";
import { removeDeletedProjectFromCache } from "@/lib/destructive-query-cache";
import { queryKeys } from "@/lib/query-keys";
import { projectsQueryOptions } from "@/hooks/use-server-state";

export interface ProjectMutationOptions {
  apiUrl?: string;
}

export interface ProjectMutations {
  createProject: (
    name: string,
    options?: ProjectMutationOptions,
  ) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<ProjectRead[] | undefined>;
  ensureProjectByName: (
    name: string,
    options?: ProjectMutationOptions,
  ) => Promise<ProjectRead>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}

interface UseProjectMutationsOptions {
  activeProjectId: string;
  apiUrl: string;
  retireRunsForProject?: (scope: { apiUrl: string; projectId: string }) => void;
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
  retireRunsForProject,
}: UseProjectMutationsOptions): ProjectMutations {
  const queryClient = useQueryClient();

  const createProjectMutation = useMutation({
    mutationFn: ({ apiUrl, name }: { apiUrl: string; name: string }) =>
      createProjectRequest(apiUrl, name),
  });
  const renameProjectMutation = useMutation({
    mutationFn: ({
      apiUrl,
      name,
      projectId,
    }: {
      apiUrl: string;
      name: string;
      projectId: string;
    }) => updateProjectName(apiUrl, projectId, name),
  });
  const deleteProjectMutation = useMutation({
    mutationFn: ({
      apiUrl,
      projectId,
    }: {
      apiUrl: string;
      projectId: string;
    }) => deleteProjectRequest(apiUrl, projectId),
  });

  const cacheProjectAtTop = useCallback(
    (project: ProjectRead, options?: ProjectMutationOptions) => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      queryClient.setQueryData<ProjectRead[]>(
        queryKeys.projects(requestApiUrl),
        (currentProjects) => projectAtTop(currentProjects, project),
      );
    },
    [apiUrl, queryClient],
  );

  const createProject = useCallback(
    async (
      name: string,
      options?: ProjectMutationOptions,
    ): Promise<ProjectRead> => {
      const trimmedName = normalizeProjectName(name);
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const project = await createProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        name: trimmedName,
      });
      cacheProjectAtTop(project, { apiUrl: requestApiUrl });
      return project;
    },
    [apiUrl, cacheProjectAtTop, createProjectMutation],
  );

  const ensureProjectByName = useCallback(
    async (
      name: string,
      options?: ProjectMutationOptions,
    ): Promise<ProjectRead> => {
      const trimmedName = normalizeProjectName(name);
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const projectsKey = queryKeys.projects(requestApiUrl);
      const cachedProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey);
      const queryProjects =
        cachedProjects ??
        (await queryClient.ensureQueryData(
          projectsQueryOptions(requestApiUrl),
        ));

      const existingProject = findProjectByName(queryProjects, trimmedName);
      if (existingProject) {
        cacheProjectAtTop(existingProject, { apiUrl: requestApiUrl });
        return existingProject;
      }

      try {
        return await createProject(trimmedName, { apiUrl: requestApiUrl });
      } catch (error) {
        if (!isApiErrorCode(error, "project_name_conflict")) {
          throw error;
        }

        await queryClient.invalidateQueries({
          exact: true,
          queryKey: projectsKey,
        });
        const refreshedProjects = await queryClient.fetchQuery(
          projectsQueryOptions(requestApiUrl),
        );
        const conflictingProject = findProjectByName(
          refreshedProjects,
          trimmedName,
        );
        if (!conflictingProject) {
          throw error;
        }

        cacheProjectAtTop(conflictingProject, { apiUrl: requestApiUrl });
        return conflictingProject;
      }
    },
    [apiUrl, cacheProjectAtTop, createProject, queryClient],
  );

  const renameProject = useCallback(
    async (targetProjectId: string, name: string): Promise<ProjectRead> => {
      const trimmedName = normalizeProjectName(name);
      const requestApiUrl = apiUrl;
      const project = await renameProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        name: trimmedName,
        projectId: targetProjectId,
      });
      const projectsKey = queryKeys.projects(requestApiUrl);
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
    },
    [apiUrl, queryClient, renameProjectMutation],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<ProjectRead[] | undefined> => {
      const requestApiUrl = apiUrl;
      const projectsKey = queryKeys.projects(requestApiUrl);
      await deleteProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        projectId: targetProjectId,
      });

      const currentProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey);
      const remainingProjects = removeProjectFromList(
        currentProjects,
        targetProjectId,
      );
      if (remainingProjects) {
        queryClient.setQueryData<ProjectRead[]>(projectsKey, remainingProjects);
      }
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: projectsKey,
      });
      try {
        retireRunsForProject?.({
          apiUrl: requestApiUrl,
          projectId: targetProjectId,
        });
        removeDeletedProjectFromCache(queryClient, {
          apiUrl: requestApiUrl,
          projectId: targetProjectId,
        });
      } catch {
        // Backend delete succeeded; dependent cache cleanup is best-effort.
      }
      return remainingProjects;
    },
    [apiUrl, deleteProjectMutation, queryClient, retireRunsForProject],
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

  const isCreatingProject =
    createProjectMutation.isPending &&
    createProjectMutation.variables?.apiUrl === apiUrl;
  const isDeletingProject =
    deleteProjectMutation.isPending &&
    deleteProjectMutation.variables?.apiUrl === apiUrl;
  const isRenamingProject =
    renameProjectMutation.isPending &&
    renameProjectMutation.variables?.apiUrl === apiUrl;

  return useMemo<ProjectMutations>(
    () => ({
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject,
      isDeletingProject,
      isRenamingProject,
      refreshProjectDocuments,
      renameProject,
    }),
    [
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject,
      isDeletingProject,
      isRenamingProject,
      refreshProjectDocuments,
      renameProject,
    ],
  );
}
