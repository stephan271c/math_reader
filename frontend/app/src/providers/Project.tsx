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
import { useQueryState } from "nuqs";

import { DEFAULT_API_URL, DEFAULT_ASSISTANT_ID } from "@/lib/chat-config";
import {
  createProject as createProjectRequest,
  listProjectDocuments,
  listProjects,
  updateProjectName,
  type DocumentRead,
  type ProjectRead,
} from "@/lib/backend-api";
import {
  parseDocumentIds,
  serializeDocumentIds,
  type PendingSelection,
} from "@/lib/chat-scope";
import { isDocumentProcessing } from "@/lib/document-status";

const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5000;

interface ProjectContextType {
  apiUrl: string;
  assistantId: string;
  projectId: string;
  setProjectId: (projectId: string) => void;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  projects: ProjectRead[];
  projectDocuments: DocumentRead[];
  loading: boolean;
  createProject: (name: string) => Promise<ProjectRead>;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

const ProjectContext = createContext<ProjectContextType | undefined>(undefined);

export function ProjectProvider({ children }: { children: ReactNode }) {
  const [apiUrl] = useQueryState("apiUrl", {
    defaultValue: DEFAULT_API_URL,
  });
  const [assistantId] = useQueryState("assistantId", {
    defaultValue: DEFAULT_ASSISTANT_ID,
  });
  const [projectId, _setProjectId] = useQueryState("projectId", {
    defaultValue: "",
  });
  const [documentIdsQuery, setDocumentIdsQuery] = useQueryState("documentIds", {
    defaultValue: "",
  });
  const [, setThreadId] = useQueryState("threadId");

  const [projects, setProjects] = useState<ProjectRead[]>([]);
  const [projectDocuments, setProjectDocuments] = useState<DocumentRead[]>([]);
  const [loading, setLoading] = useState(true);
  const previousProjectId = useRef(projectId);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listProjects(apiUrl)
      .then((items) => {
        if (cancelled) return;
        setProjects(items);
        if (!projectId && items.length > 0) {
          _setProjectId(items[0].id);
        }
      })
      .catch(console.error)
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [apiUrl, projectId, _setProjectId]);

  useEffect(() => {
    if (!projectId) {
      setProjectDocuments([]);
      return;
    }
    let cancelled = false;
    listProjectDocuments(apiUrl, projectId)
      .then((items) => {
        if (cancelled) return;
        setProjectDocuments(items);
      })
      .catch(console.error);

    return () => {
      cancelled = true;
    };
  }, [apiUrl, projectId]);

  useEffect(() => {
    if (!projectId || !projectDocuments.some(isDocumentProcessing)) {
      return;
    }

    let cancelled = false;
    const pollProjectDocuments = () => {
      listProjectDocuments(apiUrl, projectId)
        .then((items) => {
          if (!cancelled) {
            setProjectDocuments(items);
          }
        })
        .catch((error) => {
          if (!cancelled) {
            console.error(error);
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
  }, [apiUrl, projectDocuments, projectId]);

  useEffect(() => {
    if (previousProjectId.current && previousProjectId.current !== projectId) {
      setThreadId(null);
      setDocumentIdsQuery("");
    }
    previousProjectId.current = projectId;
  }, [projectId, setDocumentIdsQuery, setThreadId]);

  const selectedDocumentIds = useMemo(
    () => parseDocumentIds(documentIdsQuery),
    [documentIdsQuery],
  );

  const setProjectId = useCallback(
    (nextProjectId: string) => {
      _setProjectId(nextProjectId);
    },
    [_setProjectId],
  );

  const setSelectedDocumentIds = useCallback(
    (documentIds: string[]) => {
      setDocumentIdsQuery(serializeDocumentIds(documentIds));
    },
    [setDocumentIdsQuery],
  );

  const createProject = useCallback(
    async (name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const project = await createProjectRequest(apiUrl, trimmedName);
      setProjects((current) => [
        project,
        ...current.filter((item) => item.id !== project.id),
      ]);
      _setProjectId(project.id);
      return project;
    },
    [_setProjectId, apiUrl],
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
      setProjects((current) =>
        current.map((item) => (item.id === project.id ? project : item)),
      );
      return project;
    },
    [apiUrl],
  );

  const refreshProjectDocuments = useCallback(
    (projectIdOverride?: string) => {
      const targetProjectId = projectIdOverride ?? projectId;
      if (!targetProjectId) return;
      listProjectDocuments(apiUrl, targetProjectId)
        .then((items) => setProjectDocuments(items))
        .catch(console.error);
    },
    [apiUrl, projectId],
  );

  const value = useMemo<ProjectContextType>(
    () => ({
      apiUrl,
      assistantId,
      projectId,
      setProjectId,
      selectedDocumentIds,
      setSelectedDocumentIds,
      projects,
      projectDocuments,
      loading,
      createProject,
      renameProject,
      refreshProjectDocuments,
    }),
    [
      apiUrl,
      assistantId,
      projectId,
      setProjectId,
      selectedDocumentIds,
      setSelectedDocumentIds,
      projects,
      projectDocuments,
      loading,
      createProject,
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
        selection: PendingSelection | null,
      ) => void;
    };
    testWindow.__mathReaderSetPendingSelection = setPendingSelection;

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
