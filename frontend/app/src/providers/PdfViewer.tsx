"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import {
  type DocumentManagerCapability,
  type PDFViewerRef,
  type PluginRegistry,
} from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import { fetchDocumentPdfBuffer, type DocumentRead } from "@/lib/backend-api";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  upsertViewerDocument,
  type ViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useProject } from "@/providers/Project";

interface PdfViewerContextType {
  viewerKey: string;
  viewerRef: RefObject<PDFViewerRef | null>;
  viewerState: ViewerState;
  isReady: boolean;
  onViewerReady: (registry: PluginRegistry) => void;
  openDocument: (document: DocumentRead) => Promise<void>;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
}

const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

interface EmbedPdfDocumentState {
  id: string;
  name?: string;
  status: "loading" | "loaded" | "error";
  error: string | null;
}

interface EmbedPdfDocumentErrorEvent {
  documentId: string;
  message: string;
}

function toViewerDocument(
  document: EmbedPdfDocumentState,
): ViewerDocumentSnapshot {
  return {
    id: document.id,
    name: document.name,
    status: document.status,
    error: document.error,
  };
}

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());

  const {
    apiUrl,
    projectId,
    projectDocuments,
    selectedDocumentIds,
    setSelectedDocumentIds,
  } = useProject();

  const [viewerState, setViewerState] =
    useState<ViewerState>(createViewerState());
  const [isReady, setIsReady] = useState(false);

  const viewerKey = projectId || "no-project";

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe: () => void) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const syncFromManager = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    const openDocuments = docManager.getOpenDocuments();
    let nextState = applyViewerDocumentOrder(
      createViewerState(),
      docManager.getDocumentOrder(),
    );
    nextState = applyViewerActiveDocument(
      nextState,
      docManager.getActiveDocumentId(),
    );

    openDocuments.forEach((document) => {
      nextState = upsertViewerDocument(nextState, toViewerDocument(document));
    });

    setViewerState(nextState);
    if (
      nextState.openDocumentIds.length > 0 ||
      hydratedProjectRef.current === projectId ||
      selectedDocumentIds.length === 0
    ) {
      setSelectedDocumentIds(nextState.openDocumentIds);
    }
  }, [projectId, selectedDocumentIds.length, setSelectedDocumentIds]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      setViewerState((current) =>
        upsertViewerDocument(current, {
          id: event.documentId,
          name: current.documents[event.documentId]?.name,
          status: "error",
          error: event.message,
        }),
      );
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [],
  );

  const onViewerReady = useCallback(
    (registry: PluginRegistry) => {
      clearSubscriptions();

      const plugin = registry.getPlugin("document-manager") as {
        provides(): DocumentManagerCapability;
      } | null;
      const docManager = plugin?.provides();
      if (!docManager) {
        toast.error("PDF viewer failed to initialize document manager.");
        return;
      }

      docManagerRef.current = docManager;
      setIsReady(true);

      unsubscribeRef.current = [
        docManager.onDocumentOpened(() => syncFromManager()),
        docManager.onDocumentClosed((documentId) => {
          setViewerState((current) =>
            applyViewerClosedDocument(current, documentId),
          );
          syncFromManager();
        }),
        docManager.onActiveDocumentChanged(() => syncFromManager()),
        docManager.onDocumentOrderChanged(() => syncFromManager()),
        docManager.onDocumentError((event: EmbedPdfDocumentErrorEvent) => {
          registerDocumentError(event);
          syncFromManager();
        }),
      ];

      syncFromManager();
    },
    [clearSubscriptions, registerDocumentError, syncFromManager],
  );

  const openDocument = useCallback(
    async (document: DocumentRead) => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }
      if (docManager.isDocumentOpen(document.id)) {
        docManager.setActiveDocument(document.id);
        syncFromManager();
        return;
      }
      if (openingRef.current.has(document.id)) {
        return;
      }

      openingRef.current.add(document.id);
      const nextOrder = [...docManager.getDocumentOrder(), document.id];
      setViewerState((current) =>
        upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
          id: document.id,
          name: document.title,
          status: "loading",
          error: null,
        }),
      );
      setSelectedDocumentIds(nextOrder);

      try {
        const buffer = await fetchDocumentPdfBuffer(document.id, apiUrl);
        await docManager
          .openDocumentBuffer({
            buffer,
            name: document.title,
            documentId: document.id,
            autoActivate: true,
          })
          .toPromise();
        syncFromManager();
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: document.id,
            name: document.title,
            status: "error",
            error: message,
          }),
        );
        syncFromManager();
        toast.error("Failed to open PDF", {
          description: message,
        });
      } finally {
        openingRef.current.delete(document.id);
      }
    },
    [apiUrl, setSelectedDocumentIds, syncFromManager],
  );

  const activateDocument = useCallback((documentId: string) => {
    const docManager = docManagerRef.current;
    if (!docManager || !docManager.isDocumentOpen(documentId)) {
      return;
    }
    docManager.setActiveDocument(documentId);
    setViewerState((current) => applyViewerActiveDocument(current, documentId));
  }, []);

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      await docManager.closeDocument(documentId).toPromise();
      syncFromManager();
    },
    [syncFromManager],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) => viewerState.openDocumentIds.includes(documentId),
    [viewerState.openDocumentIds],
  );

  useEffect(() => {
    clearSubscriptions();
    docManagerRef.current = null;
    openingRef.current.clear();
    hydratedProjectRef.current = null;
    setIsReady(false);
    setViewerState(createViewerState());
  }, [clearSubscriptions, projectId]);

  useEffect(() => {
    if (!isReady || hydratedProjectRef.current === projectId) {
      return;
    }
    if (!selectedDocumentIds.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    hydratedProjectRef.current = projectId;
    const bootstrapDocuments = projectDocuments.filter((document) =>
      selectedDocumentIds.includes(document.id),
    );

    void (async () => {
      for (const document of bootstrapDocuments) {
        // Hydrate URL-selected documents back into viewer tabs on initial load.
        await openDocument(document);
      }
    })();
  }, [isReady, openDocument, projectDocuments, projectId, selectedDocumentIds]);

  useEffect(
    () => () => {
      clearSubscriptions();
    },
    [clearSubscriptions],
  );

  const value = useMemo(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      isReady,
      onViewerReady,
      openDocument,
      activateDocument,
      closeDocument,
      isDocumentOpen,
    }),
    [
      activateDocument,
      closeDocument,
      isDocumentOpen,
      isReady,
      onViewerReady,
      openDocument,
      viewerKey,
      viewerState,
    ],
  );

  return (
    <PdfViewerContext.Provider value={value}>
      {children}
    </PdfViewerContext.Provider>
  );
}

export function usePdfViewer() {
  const context = useContext(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
