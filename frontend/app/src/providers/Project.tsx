"use client";

import {
  createContext,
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
  fetchProjectDocuments,
  fetchProjects,
  type DocumentRead,
  type ProjectRead,
} from "@/lib/backend-api";
import {
  parseDocumentIds,
  serializeDocumentIds,
  type PendingSelection,
} from "@/lib/chat-scope";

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
  refreshProjectDocuments: () => void;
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
    fetchProjects(apiUrl)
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
    fetchProjectDocuments(apiUrl, projectId)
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

  const setProjectId = (nextProjectId: string) => {
    _setProjectId(nextProjectId);
  };

  const setSelectedDocumentIds = (documentIds: string[]) => {
    setDocumentIdsQuery(serializeDocumentIds(documentIds));
  };

  const refreshProjectDocuments = () => {
    if (!projectId) return;
    fetchProjectDocuments(apiUrl, projectId)
      .then((items) => setProjectDocuments(items))
      .catch(console.error);
  };

  return (
    <ProjectContext.Provider
      value={{
        apiUrl,
        assistantId,
        projectId,
        setProjectId,
        selectedDocumentIds,
        setSelectedDocumentIds,
        projects,
        projectDocuments,
        loading,
        refreshProjectDocuments,
      }}
    >
      {children}
    </ProjectContext.Provider>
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

  return (
    <SelectionContext.Provider value={{ pendingSelection, setPendingSelection }}>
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
