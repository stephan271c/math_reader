"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import { useSearchParams } from "next/navigation";
import { useQueryState } from "nuqs";

import { DEFAULT_API_URL, DEFAULT_ASSISTANT_ID } from "@/lib/chat-config";
import {
  createProject as createProjectRequest,
  deleteProject as deleteProjectRequest,
  listProjectDocuments,
  listProjects,
  updateProjectName,
  type DocumentRead,
  type ProjectRead,
} from "@/lib/backend-api";
import {
  createPendingSelection,
  parseDocumentIds,
  serializeDocumentIds,
  type PendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat-scope";
import { isDocumentProcessing } from "@/lib/document-status";
import { logApiError } from "@/lib/frontend-logger";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { loadActiveProjectDocuments } from "./project-document-load";
import {
  PROJECT_TRANSITION_RESET_ORDER,
  initialProjectSessionState,
  normalizeActiveProjectId,
  planProjectTransition,
  projectSessionReducer,
  projectTokensEqual,
  type ProjectOwnershipToken,
  type ProjectSessionAction,
  type ProjectSessionState,
  type ProjectTransitionEffectPlan,
  type ProjectTransitionResetHandler,
  type ProjectTransitionResetOperation,
} from "./project-transition";

const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5000;

export {
  PROJECT_TRANSITION_RESET_ORDER,
  initialProjectSessionState,
  normalizeActiveProjectId,
  planProjectTransition,
  projectSessionReducer,
  projectTokenOwnsProject,
  projectTokensEqual,
} from "./project-transition";

type ProjectTransitionResetHandlerSets = Record<
  ProjectTransitionResetOperation,
  Set<ProjectTransitionResetHandler>
>;

type ProjectListRestorePlan = {
  requestedProjectId: string;
  transitionType: "restore-from-query" | "restore-from-workspace";
  updateUrl: boolean;
};

function createProjectTransitionResetHandlerSets(): ProjectTransitionResetHandlerSets {
  return {
    chatState: new Set(),
    threadState: new Set(),
    viewerState: new Set(),
  };
}

export function initialDataMatchesProjectSource(
  initialData: InitialWorkspaceData | null | undefined,
  apiUrl: string,
): initialData is InitialWorkspaceData {
  return Boolean(initialData && initialData.apiUrl === apiUrl);
}

export function createInitialProjectSessionState(
  initialData: InitialWorkspaceData | null | undefined,
  apiUrl: string,
): ProjectSessionState {
  if (!initialDataMatchesProjectSource(initialData, apiUrl)) {
    return initialProjectSessionState;
  }

  const projectDocuments: ProjectSessionState["projectDocuments"] =
    initialData.activeProjectId
      ? {
          documents: initialData.projectDocuments ?? [],
          error: null,
          loadGeneration: 0,
          projectId: initialData.activeProjectId,
          projectSourceKey: apiUrl,
          status: initialData.projectDocuments ? "ready" : "idle",
        }
      : {
          documents: [],
          error: null,
          loadGeneration: 0,
          projectId: "",
          projectSourceKey: apiUrl,
          status: "ready" as const,
        };

  return {
    activeProjectId: initialData.activeProjectId,
    projectDocuments,
    projectSourceKey: apiUrl,
    projects: initialData.projects,
    projectsLoading: false,
  };
}

export function planProjectListRestore({
  hasProjectIdQuery,
  persistedProjectId,
  projects,
  queryProjectId,
}: {
  hasProjectIdQuery: boolean;
  persistedProjectId: string | null | undefined;
  projects: ProjectRead[];
  queryProjectId: string;
}): ProjectListRestorePlan {
  const validProjectIdSet = new Set(projects.map((item) => item.id));

  if (!projects.length) {
    return {
      requestedProjectId: "",
      transitionType: "restore-from-query",
      updateUrl: hasProjectIdQuery,
    };
  }

  if (!queryProjectId) {
    const restorePersistedProject =
      !hasProjectIdQuery &&
      typeof persistedProjectId === "string" &&
      validProjectIdSet.has(persistedProjectId);
    return {
      requestedProjectId: restorePersistedProject
        ? persistedProjectId!
        : projects[0].id,
      transitionType: restorePersistedProject
        ? "restore-from-workspace"
        : "restore-from-query",
      updateUrl: true,
    };
  }

  const requestedProjectId = normalizeActiveProjectId(projects, queryProjectId);
  return {
    requestedProjectId,
    transitionType: "restore-from-query",
    updateUrl: requestedProjectId !== queryProjectId,
  };
}

interface ProjectContextType {
  apiUrl: string;
  assistantId: string;
  projectId: string;
  getProjectOwnershipToken: () => ProjectOwnershipToken;
  isProjectOwnershipTokenCurrent: (token: ProjectOwnershipToken) => boolean;
  registerProjectTransitionResetHandler: (
    operation: ProjectTransitionResetOperation,
    handler: ProjectTransitionResetHandler,
  ) => () => void;
  setProjectId: (projectId: string) => void;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  projects: ProjectRead[];
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  loading: boolean;
  activateProject: (project: ProjectRead) => void;
  createProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

const ProjectContext = createContext<ProjectContextType | undefined>(undefined);

export function ProjectProvider({
  children,
  initialData,
}: {
  children: ReactNode;
  initialData?: InitialWorkspaceData | null;
}) {
  const [apiUrl] = useQueryState("apiUrl", {
    defaultValue: DEFAULT_API_URL,
  });
  const [assistantId] = useQueryState("assistantId", {
    defaultValue: DEFAULT_ASSISTANT_ID,
  });
  const [queryProjectId, _setProjectId] = useQueryState("projectId", {
    defaultValue: "",
  });
  const [documentIdsQuery, setDocumentIdsQuery] = useQueryState("documentIds", {
    defaultValue: "",
  });
  const [, setThreadId] = useQueryState("threadId");
  const searchParams = useSearchParams();
  const hasProjectIdQuery = searchParams.has("projectId");
  const initialSessionRef = useRef<ProjectSessionState>(
    createInitialProjectSessionState(initialData, apiUrl),
  );
  const initialProjectSeedRef = useRef<InitialWorkspaceData | null>(
    initialDataMatchesProjectSource(initialData, apiUrl) ? initialData : null,
  );
  const projectOwnershipTokenRef = useRef<ProjectOwnershipToken>({
    projectId: initialSessionRef.current.activeProjectId || queryProjectId,
    revision: initialSessionRef.current.activeProjectId ? 1 : 0,
  });

  const [session, setSession] = useState<ProjectSessionState>(
    initialSessionRef.current,
  );
  const sessionRef = useRef<ProjectSessionState>(initialSessionRef.current);
  const pendingProjectIdRef = useRef<string | null>(null);
  const documentLoadGenerationRef = useRef(0);
  const projectTransitionResetHandlersRef =
    useRef<ProjectTransitionResetHandlerSets>(
      createProjectTransitionResetHandlerSets(),
    );
  const activeProjectId = session.activeProjectId;
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );
  const pruneWorkspaceProjects = useWorkspaceStateStore(
    (state) => state.pruneProjects,
  );
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );

  const advanceProjectOwnershipToken = useCallback(
    (nextProjectId: string, forceRevision = false) => {
      const current = projectOwnershipTokenRef.current;
      if (current.projectId === nextProjectId && !forceRevision) {
        return current;
      }
      const nextToken = {
        projectId: nextProjectId,
        revision: current.revision + 1,
      };
      projectOwnershipTokenRef.current = nextToken;
      return nextToken;
    },
    [],
  );

  const getProjectOwnershipToken = useCallback(
    () => ({ ...projectOwnershipTokenRef.current }),
    [],
  );

  const isProjectOwnershipTokenCurrent = useCallback(
    (token: ProjectOwnershipToken) => {
      return projectTokensEqual(projectOwnershipTokenRef.current, token);
    },
    [],
  );

  const resetScopedProjectQuery = useCallback(() => {
    setThreadId(null);
    setDocumentIdsQuery("");
  }, [setDocumentIdsQuery, setThreadId]);

  const registerProjectTransitionResetHandler = useCallback(
    (
      operation: ProjectTransitionResetOperation,
      handler: ProjectTransitionResetHandler,
    ) => {
      projectTransitionResetHandlersRef.current[operation].add(handler);
      return () => {
        projectTransitionResetHandlersRef.current[operation].delete(handler);
      };
    },
    [],
  );

  const dispatchProjectSessionAction = useCallback(
    (action: ProjectSessionAction) => {
      const nextSession = projectSessionReducer(sessionRef.current, action);
      sessionRef.current = nextSession;
      setSession(nextSession);
    },
    [],
  );

  const refreshDocumentsForProject = useCallback(
    (projectId: string, options: { notifyLoading?: boolean } = {}) => {
      const projectSourceKey = apiUrl;
      const generation = documentLoadGenerationRef.current + 1;
      documentLoadGenerationRef.current = generation;
      void loadActiveProjectDocuments({
        apiUrl,
        dispatch: dispatchProjectSessionAction,
        isCancelled: () => documentLoadGenerationRef.current !== generation,
        listProjectDocuments,
        loadGeneration: generation,
        notifyLoading: options.notifyLoading,
        onError: (error) => {
          logApiError("Failed to load project documents", error);
        },
        projectId,
        projectSourceKey,
      });
    },
    [apiUrl, dispatchProjectSessionAction],
  );

  const executeProjectTransitionEffects = useCallback(
    (plan: ProjectTransitionEffectPlan) => {
      const { context } = plan;
      const projectToken = advanceProjectOwnershipToken(
        context.nextProjectId,
        context.forceProjectOwnershipRevision,
      );
      const resetContext = {
        nextProjectId: context.nextProjectId,
        previousProjectId: context.previousProjectId,
        projectChanged: context.projectChanged,
        projectSourceChanged: context.projectSourceChanged,
        projectToken,
      };

      for (const effect of plan.effects) {
        switch (effect.type) {
          case "prune-workspace-projects":
            pruneWorkspaceProjects(effect.validProjectIds);
            break;
          case "remove-project-workspace":
            removeProjectWorkspace(effect.projectId);
            break;
          case "reset-scopes":
            for (const operation of PROJECT_TRANSITION_RESET_ORDER) {
              for (const reset of Array.from(
                projectTransitionResetHandlersRef.current[operation],
              )) {
                reset(resetContext);
              }
            }
            break;
          case "reset-scoped-query":
            resetScopedProjectQuery();
            break;
          case "persist-workspace-project":
            setWorkspaceActiveProjectId(effect.projectId);
            break;
          case "update-url-project":
            pendingProjectIdRef.current = effect.projectId;
            _setProjectId(effect.projectId);
            break;
          case "refresh-documents":
            refreshDocumentsForProject(effect.projectId);
            break;
          default: {
            const exhaustiveEffect: never = effect;
            return exhaustiveEffect;
          }
        }
      }
    },
    [
      _setProjectId,
      advanceProjectOwnershipToken,
      pruneWorkspaceProjects,
      refreshDocumentsForProject,
      removeProjectWorkspace,
      resetScopedProjectQuery,
      setWorkspaceActiveProjectId,
    ],
  );

  const commitActiveProjectTransition = useCallback(
    (
      command: Parameters<typeof planProjectTransition>[1],
      options: Parameters<typeof planProjectTransition>[2] = {},
    ) => {
      const transition = planProjectTransition(
        sessionRef.current,
        command,
        options,
      );
      sessionRef.current = transition.state;
      setSession(transition.state);
      executeProjectTransitionEffects(transition.effects);
    },
    [executeProjectTransitionEffects],
  );

  useEffect(() => {
    let cancelled = false;
    const projectSourceKey = apiUrl;

    const restoreProjects = (items: ProjectRead[]) => {
      const restorePlan = planProjectListRestore({
        hasProjectIdQuery,
        persistedProjectId: useWorkspaceStateStore.getState().activeProjectId,
        projects: items,
        queryProjectId,
      });

      commitActiveProjectTransition(
        {
          type: restorePlan.transitionType,
          requestedProjectId: restorePlan.requestedProjectId,
          projectSourceKey,
          projects: items,
        },
        { updateUrl: restorePlan.updateUrl },
      );
    };

    const initialProjectSeed = initialProjectSeedRef.current;
    if (initialProjectSeed?.apiUrl === apiUrl) {
      initialProjectSeedRef.current = null;
      restoreProjects(initialProjectSeed.projects);
      return;
    }
    initialProjectSeedRef.current = null;

    const currentSession = sessionRef.current;
    if (
      currentSession.projectSourceKey === projectSourceKey &&
      !currentSession.projectsLoading
    ) {
      restoreProjects(currentSession.projects);
      return;
    }

    commitActiveProjectTransition({
      type: "project-source-loading",
      projectSourceKey,
    });
    listProjects(apiUrl)
      .then((items) => {
        if (cancelled) return;
        restoreProjects(items);
      })
      .catch((error) => {
        if (cancelled) return;
        dispatchProjectSessionAction({
          type: "projectsLoadFailed",
          error,
          projectSourceKey,
        });
        logApiError("Failed to load projects", error);
      });

    return () => {
      cancelled = true;
    };
  }, [
    apiUrl,
    commitActiveProjectTransition,
    dispatchProjectSessionAction,
    hasProjectIdQuery,
    queryProjectId,
  ]);

  useEffect(() => {
    if (pendingProjectIdRef.current === queryProjectId) {
      pendingProjectIdRef.current = null;
      return;
    }
    if (activeProjectId === queryProjectId) {
      return;
    }
    if (pendingProjectIdRef.current !== null) {
      return;
    }

    commitActiveProjectTransition(
      { type: "switch-project", projectId: queryProjectId },
      {
        resetScopedQuery: Boolean(activeProjectId),
      },
    );
  }, [activeProjectId, commitActiveProjectTransition, queryProjectId]);

  useEffect(() => {
    const currentSession = sessionRef.current;
    if (
      currentSession.projectDocuments.projectId !== activeProjectId ||
      currentSession.projectDocuments.status !== "idle"
    ) {
      return;
    }
    refreshDocumentsForProject(activeProjectId);
  }, [activeProjectId, refreshDocumentsForProject]);

  useEffect(() => {
    if (
      !activeProjectId ||
      !session.projectDocuments.documents.some(isDocumentProcessing)
    ) {
      return;
    }

    const pollingProjectId = activeProjectId;
    const pollingLoadGeneration = session.projectDocuments.loadGeneration;
    const pollingProjectSourceKey = session.projectDocuments.projectSourceKey;
    let cancelled = false;
    const pollProjectDocuments = () => {
      listProjectDocuments(apiUrl, pollingProjectId)
        .then((items) => {
          if (!cancelled) {
            dispatchProjectSessionAction({
              type: "documentsLoaded",
              documents: items,
              loadGeneration: pollingLoadGeneration,
              projectId: pollingProjectId,
              projectSourceKey: pollingProjectSourceKey,
            });
          }
        })
        .catch((error) => {
          if (!cancelled) {
            logApiError("Failed to poll project documents", error);
          }
        });
    };

    const intervalId = window.setInterval(
      pollProjectDocuments,
      DOCUMENT_STATUS_POLL_INTERVAL_MS,
    );

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [
    activeProjectId,
    apiUrl,
    dispatchProjectSessionAction,
    session.projectDocuments.documents,
    session.projectDocuments.loadGeneration,
    session.projectDocuments.projectSourceKey,
  ]);

  const selectedDocumentIds = useMemo(
    () => parseDocumentIds(documentIdsQuery),
    [documentIdsQuery],
  );

  const setProjectId = useCallback(
    (nextProjectId: string) => {
      commitActiveProjectTransition(
        { type: "switch-project", projectId: nextProjectId },
        {
          resetScopedQuery: true,
          updateUrl: true,
        },
      );
    },
    [commitActiveProjectTransition],
  );

  const setSelectedDocumentIds = useCallback(
    (documentIds: string[]) => {
      setDocumentIdsQuery(serializeDocumentIds(documentIds));
    },
    [setDocumentIdsQuery],
  );

  const activateProject = useCallback(
    (project: ProjectRead) => {
      const projectSourceKey = apiUrl;
      commitActiveProjectTransition(
        { type: "activate-project", project, projectSourceKey },
        {
          resetScopedQuery: true,
          updateUrl: true,
        },
      );
    },
    [apiUrl, commitActiveProjectTransition],
  );

  const createProject = useCallback(
    async (name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const projectSourceKey = apiUrl;
      const project = await createProjectRequest(apiUrl, trimmedName);
      commitActiveProjectTransition(
        { type: "create-active-project", project, projectSourceKey },
        {
          resetScopedQuery: true,
          updateUrl: true,
        },
      );
      return project;
    },
    [apiUrl, commitActiveProjectTransition],
  );

  const renameProject = useCallback(
    async (targetProjectId: string, name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const project = await updateProjectName(
        apiUrl,
        targetProjectId,
        trimmedName,
      );
      dispatchProjectSessionAction({
        type: "projectRenamed",
        project,
        projectSourceKey: apiUrl,
      });
      return project;
    },
    [apiUrl, dispatchProjectSessionAction],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<void> => {
      const projectSourceKey = apiUrl;
      await deleteProjectRequest(apiUrl, targetProjectId);
      commitActiveProjectTransition(
        {
          type: "delete-project",
          projectId: targetProjectId,
          projectSourceKey,
        },
        {
          resetScopedQuery: true,
          updateUrl: true,
        },
      );
    },
    [apiUrl, commitActiveProjectTransition],
  );

  const refreshProjectDocuments = useCallback(
    (projectIdOverride?: string) => {
      const targetProjectId = projectIdOverride ?? activeProjectId;
      if (!targetProjectId) return;
      if (targetProjectId !== sessionRef.current.activeProjectId) return;
      refreshDocumentsForProject(targetProjectId, { notifyLoading: false });
    },
    [activeProjectId, refreshDocumentsForProject],
  );

  const value = useMemo<ProjectContextType>(
    () => ({
      apiUrl,
      assistantId,
      projectId: activeProjectId,
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      registerProjectTransitionResetHandler,
      setProjectId,
      selectedDocumentIds,
      setSelectedDocumentIds,
      projects: session.projects,
      projectDocuments: session.projectDocuments.documents,
      projectDocumentsLoaded:
        session.projectDocuments.status === "ready" ||
        session.projectDocuments.status === "error",
      loading: session.projectsLoading,
      activateProject,
      createProject,
      deleteProject,
      renameProject,
      refreshProjectDocuments,
    }),
    [
      apiUrl,
      activeProjectId,
      assistantId,
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      registerProjectTransitionResetHandler,
      setProjectId,
      selectedDocumentIds,
      setSelectedDocumentIds,
      session.projects,
      session.projectDocuments.documents,
      session.projectDocuments.status,
      session.projectsLoading,
      activateProject,
      createProject,
      deleteProject,
      renameProject,
      refreshProjectDocuments,
    ],
  );

  return (
    <ProjectContext.Provider value={value}>{children}</ProjectContext.Provider>
  );
}

export function useProject() {
  const context = useContext(ProjectContext);
  if (!context) {
    throw new Error("useProject must be used within a ProjectProvider");
  }
  return context;
}

interface SelectionContextType {
  pendingSelection: PendingSelection | null;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
}

const SelectionContext = createContext<SelectionContextType | undefined>(
  undefined,
);

export function SelectionProvider({ children }: { children: ReactNode }) {
  const [pendingSelection, setPendingSelection] =
    useState<PendingSelection | null>(null);
  const value = useMemo<SelectionContextType>(
    () => ({ pendingSelection, setPendingSelection }),
    [pendingSelection],
  );

  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;

    const testWindow = window as typeof window & {
      __mathReaderSetPendingSelection?: (
        selection: PendingSelectionInput | null,
      ) => void;
    };
    testWindow.__mathReaderSetPendingSelection = (selection) => {
      setPendingSelection(
        selection ? createPendingSelection(selection) : null,
      );
    };

    return () => {
      delete testWindow.__mathReaderSetPendingSelection;
    };
  }, []);

  return (
    <SelectionContext.Provider value={value}>
      {children}
    </SelectionContext.Provider>
  );
}

export function useSelection() {
  const context = useContext(SelectionContext);
  if (!context) {
    throw new Error("useSelection must be used within a SelectionProvider");
  }
  return context;
}
