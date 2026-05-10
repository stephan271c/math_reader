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
  PdfAnnotationSubtype,
  type DocumentManagerCapability,
  type AnnotationCapability,
  type PDFViewerRef,
  type PluginRegistry,
} from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import {
  getDocumentPdfBuffer,
  getProjectByName,
  resolveDocumentSelection,
  uploadProjectDocument,
  type DocumentRead,
} from "@/lib/backend-api";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { isDocumentRetryableFailure } from "@/lib/document-status";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import { type RegionGeometry } from "@/lib/pdf-highlights";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  hasOpenViewerDocument,
  upsertViewerDocument,
  viewerDocumentIdMatches,
  type ViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import { useProject, useSelection } from "@/providers/Project";

interface PdfViewerContextType {
  viewerKey: string;
  viewerRef: RefObject<PDFViewerRef | null>;
  viewerState: ViewerState;
  isReady: boolean;
  onViewerReady: (registry: PluginRegistry) => void;
  openDocument: (document: DocumentRead) => Promise<void>;
  openLocalDocument: (file: File) => Promise<string | null>;
  retryUpload: (viewerDocumentId: string) => void;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
  resolveDocumentId: (viewerId: string) => string;
  highlightDocumentRegions: (
    documentId: string,
    regions: RegionGeometry[],
  ) => Promise<void>;
  clearDocumentHighlights: (documentId?: string) => void;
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

interface EmbedPdfRect {
  origin?: {
    x: number;
    y: number;
  };
  size?: {
    width: number;
    height: number;
  };
  x?: number;
  y?: number;
  width?: number;
  height?: number;
}

interface EmbedPdfFormattedSelection {
  pageIndex: number;
  rect: EmbedPdfRect;
  segmentRects: EmbedPdfRect[];
}

interface EmbedPdfSelectionScope {
  getFormattedSelection: () => EmbedPdfFormattedSelection[];
  getSelectedText: () => {
    toPromise: () => Promise<string[]>;
  };
}

interface EmbedPdfSelectionCapability {
  forDocument: (documentId: string) => EmbedPdfSelectionScope;
  onSelectionChange: (
    listener: (event: {
      documentId: string;
      selection: unknown | null;
      modeId: string;
    }) => void,
  ) => () => void;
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

interface ViewerHighlightAnnotationRef {
  id: string;
  pageIndex: number;
}

interface ViewerRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

function toRect(region: RegionGeometry): ViewerRect | null {
  const bbox = region.bbox_2d;
  if (!bbox || bbox.length !== 4) {
    return null;
  }
  const [x0, y0, x1, y1] = bbox;
  if ([x0, y0, x1, y1].some((value) => !Number.isFinite(value))) {
    return null;
  }

  const left = Math.min(x0, x1);
  const top = Math.min(y0, y1);
  const right = Math.max(x0, x1);
  const bottom = Math.max(y0, y1);
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

function unionRects(rects: ViewerRect[]): ViewerRect | null {
  if (!rects.length) {
    return null;
  }
  const left = Math.min(...rects.map((rect) => rect.origin.x));
  const top = Math.min(...rects.map((rect) => rect.origin.y));
  const right = Math.max(
    ...rects.map((rect) => rect.origin.x + rect.size.width),
  );
  const bottom = Math.max(
    ...rects.map((rect) => rect.origin.y + rect.size.height),
  );
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());
  const selectionRequestRef = useRef(0);
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );
  const idMapRef = useRef<Map<string, string>>(new Map());
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const fileCacheRef = useRef<Map<string, File>>(new Map());

  const {
    apiUrl,
    projectId,
    projectDocuments,
    selectedDocumentIds,
    setSelectedDocumentIds,
    createProject,
    refreshProjectDocuments,
  } = useProject();
  const extractionSettings = useExtractionSettings();
  const { pendingSelection, setPendingSelection } = useSelection();

  const [viewerState, setViewerState] =
    useState<ViewerState>(createViewerState());
  const [isReady, setIsReady] = useState(false);

  const viewerKey = projectId || "no-project";

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe: () => void) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const clearDocumentHighlights = useCallback((documentId?: string) => {
    const annotation = annotationRef.current;
    if (!annotation) {
      if (documentId) {
        delete highlightRefs.current[documentId];
      } else {
        highlightRefs.current = {};
      }
      return;
    }

    const documentIds = documentId
      ? [documentId]
      : Object.keys(highlightRefs.current);

    documentIds.forEach((id) => {
      const refs = highlightRefs.current[id] ?? [];
      if (!refs.length) {
        delete highlightRefs.current[id];
        return;
      }

      refs.forEach((ref) => {
        annotation.purgeAnnotation(ref.pageIndex, ref.id, id);
      });
      delete highlightRefs.current[id];
    });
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
      const resolvedIds = nextState.openDocumentIds.map(
        (id) => idMapRef.current.get(id) ?? id,
      );
      setSelectedDocumentIds(resolvedIds);
    }
  }, [projectId, selectedDocumentIds.length, setSelectedDocumentIds]);

  const syncResolvedDocumentSelection = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    setSelectedDocumentIds(
      docManager
        .getDocumentOrder()
        .map((id) => idMapRef.current.get(id) ?? id),
    );
  }, [setSelectedDocumentIds]);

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

  const clearPendingSelectionForDocument = useCallback(
    (documentId: string) => {
      selectionRequestRef.current += 1;
      setPendingSelection((current) =>
        current &&
        viewerDocumentIdMatches(
          current.document_id,
          documentId,
          idMapRef.current,
        )
          ? null
          : current,
      );
    },
    [setPendingSelection],
  );

  const syncPendingSelection = useCallback(
    async (
      capability: EmbedPdfSelectionCapability,
      documentId: string,
      hasSelection: boolean,
    ) => {
      if (!hasSelection) {
        clearPendingSelectionForDocument(documentId);
        return;
      }

      const requestId = selectionRequestRef.current + 1;
      selectionRequestRef.current = requestId;

      try {
        const scope = capability.forDocument(documentId);
        const formattedSelections = scope.getFormattedSelection();
        const textSegments = await scope.getSelectedText().toPromise();

        if (selectionRequestRef.current !== requestId) {
          return;
        }

        const rawSelection = buildPendingSelectionFromEmbedPdf(
          documentId,
          formattedSelections,
          textSegments,
        );

        if (!rawSelection) {
          clearPendingSelectionForDocument(documentId);
          return;
        }

        // Resolve the raw document ID through the viewer id map.
        const resolvedDocId =
          idMapRef.current.get(documentId) ?? documentId;

        // Try to resolve through the backend alignment index.
        try {
          const resolved = await resolveDocumentSelection(
            apiUrl,
            resolvedDocId,
            {
              pages: rawSelection.pages,
              text: rawSelection.text,
            },
          );

          if (selectionRequestRef.current !== requestId) {
            return;
          }

          setPendingSelection((current) => {
            if (selectionRequestRef.current !== requestId) {
              return current;
            }
            return pendingSelectionFromResolvedSelection(
              rawSelection,
              resolvedDocId,
              resolved,
            );
          });
        } catch {
          if (selectionRequestRef.current !== requestId) {
            return;
          }
          setPendingSelection((current) => {
            if (selectionRequestRef.current !== requestId) {
              return current;
            }
            return pendingSelectionFromResolutionFailure(
              rawSelection,
              resolvedDocId,
            );
          });
          toast.error("Selection resolution failed", {
            description:
              "Using raw PDF text because OCR or alignment is unavailable.",
          });
        }
      } catch {
        if (selectionRequestRef.current !== requestId) {
          return;
        }
        clearPendingSelectionForDocument(documentId);
      }
    },
    [apiUrl, clearPendingSelectionForDocument, setPendingSelection],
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

      const selectionCapability = (
        registry.getPlugin("selection") as {
          provides(): EmbedPdfSelectionCapability;
        } | null
      )?.provides();
      annotationRef.current =
        (
          registry.getPlugin("annotation") as {
            provides(): AnnotationCapability;
          } | null
        )?.provides() ?? null;

      unsubscribeRef.current = [
        docManager.onDocumentOpened(() => syncFromManager()),
        docManager.onDocumentClosed((documentId) => {
          clearPendingSelectionForDocument(documentId);
          clearDocumentHighlights(documentId);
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
        ...(selectionCapability
          ? [
              selectionCapability.onSelectionChange((event) => {
                void syncPendingSelection(
                  selectionCapability,
                  event.documentId,
                  event.selection !== null,
                );
              }),
            ]
          : []),
      ];

      syncFromManager();
    },
    [
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      clearSubscriptions,
      registerDocumentError,
      syncFromManager,
      syncPendingSelection,
    ],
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
        const buffer = await getDocumentPdfBuffer(document.id, apiUrl);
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

  const openLocalDocument = useCallback(
    async (file: File): Promise<string | null> => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return null;
      }

      if (!projectId) {
        try {
          const desiredName = projectNameFromFileName(file.name);
          let project = await getProjectByName(apiUrl, desiredName);
          if (!project) {
            try {
              project = await createProject(desiredName);
            } catch (error) {
              if (error instanceof Error && error.message.includes("409")) {
                project = await getProjectByName(apiUrl, desiredName);
              }
              if (!project) throw error;
            }
          }
          const document = await uploadProjectDocument(
            apiUrl,
            project.id,
            file,
            file.name,
            extractionSettings,
          );
          refreshProjectDocuments(project.id);
          setSelectedDocumentIds([document.id]);
          if (isDocumentRetryableFailure(document)) {
            toast.warning("PDF saved, OCR could not be queued", {
              description: `${file.name} is synced to the project. Retry OCR from the document list.`,
            });
          } else {
            toast.success("Upload complete", {
              description: `${file.name} is now synced to the project.`,
            });
          }
          return document.id;
        } catch (error) {
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          toast.error("Upload failed", {
            description: message,
          });
          return null;
        }
      }

      const tempId = crypto.randomUUID();

      try {
        const buffer = await file.arrayBuffer();
        bufferCacheRef.current.set(tempId, buffer);
        fileCacheRef.current.set(tempId, file);

        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        setViewerState((current) =>
          upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
            id: tempId,
            name: file.name,
            status: "loading",
            error: null,
            uploadStatus: "uploading",
          }),
        );
        setSelectedDocumentIds(nextOrder);

        await docManager
          .openDocumentBuffer({
            buffer,
            name: file.name,
            documentId: tempId,
            autoActivate: true,
          })
          .toPromise();

        syncFromManager();

        // Fire-and-forget background upload.
        void uploadProjectDocument(
          apiUrl,
          projectId,
          file,
          file.name,
          extractionSettings,
        )
          .then((doc) => {
            idMapRef.current.set(tempId, doc.id);
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? file.name,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "synced",
              }),
            );
            refreshProjectDocuments(projectId);
            if (isDocumentRetryableFailure(doc)) {
              toast.warning("PDF saved, OCR could not be queued", {
                description: `${file.name} is synced to the project. Retry OCR from the document list.`,
              });
            } else {
              toast.success("Upload complete", {
                description: `${file.name} is now synced to the project.`,
              });
            }
            syncResolvedDocumentSelection();
          })
          .catch((error) => {
            const message =
              error instanceof Error ? error.message : "Upload failed.";
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? file.name,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "error",
              }),
            );
            refreshProjectDocuments(projectId);
            toast.error("Upload failed", {
              description: `The PDF is viewable locally, but backend upload failed. ${message}`,
            });
          });

        return tempId;
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: tempId,
            name: file.name,
            status: "error",
            error: message,
            uploadStatus: "error",
          }),
        );
        syncFromManager();
        toast.error("Failed to open PDF", { description: message });
        return null;
      }
    },
    [
      apiUrl,
      createProject,
      extractionSettings,
      projectId,
      refreshProjectDocuments,
      setSelectedDocumentIds,
      syncResolvedDocumentSelection,
      syncFromManager,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const file = fileCacheRef.current.get(viewerDocumentId);
      if (!file || !projectId) return;

      setViewerState((current) =>
        upsertViewerDocument(current, {
          id: viewerDocumentId,
          name: current.documents[viewerDocumentId]?.name ?? file.name,
          status: current.documents[viewerDocumentId]?.status ?? "loaded",
          error: null,
          uploadStatus: "uploading",
        }),
      );

      void uploadProjectDocument(
        apiUrl,
        projectId,
        file,
        file.name,
        extractionSettings,
      )
        .then((doc) => {
          idMapRef.current.set(viewerDocumentId, doc.id);
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? file.name,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "synced",
            }),
          );
          refreshProjectDocuments(projectId);
          if (isDocumentRetryableFailure(doc)) {
            toast.warning("PDF saved, OCR could not be queued", {
              description: `${file.name} is synced to the project. Retry OCR from the document list.`,
            });
          } else {
            toast.success("Upload complete", {
              description: `${file.name} is now synced to the project.`,
            });
          }
          syncResolvedDocumentSelection();
        })
        .catch((error) => {
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? file.name,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "error",
            }),
          );
          refreshProjectDocuments(projectId);
          toast.error("Upload failed", {
            description: message,
          });
        });
    },
    [
      apiUrl,
      extractionSettings,
      projectId,
      refreshProjectDocuments,
      syncResolvedDocumentSelection,
    ],
  );

  const resolveDocumentId = useCallback(
    (viewerId: string): string => idMapRef.current.get(viewerId) ?? viewerId,
    [],
  );

  const highlightDocumentRegions = useCallback(
    async (documentId: string, regions: RegionGeometry[]) => {
      const docManager = docManagerRef.current;
      const annotation = annotationRef.current;
      if (!docManager || !annotation) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const normalized = regions
        .map((region) => ({
          pageIndex: region.page_index,
          rect: toRect(region),
        }))
        .filter(
          (
            item,
          ): item is {
            pageIndex: number;
            rect: ViewerRect;
          } => item.rect !== null,
        );

      if (!normalized.length) {
        toast.error("No usable highlight geometry was available.");
        return;
      }

      if (!docManager.isDocumentOpen(documentId)) {
        const document = projectDocuments.find(
          (item) => item.id === documentId,
        );
        if (!document) {
          toast.error("Document is not available in the current project.");
          return;
        }
        await openDocument(document);
      }

      docManager.setActiveDocument(documentId);
      clearDocumentHighlights(documentId);

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, ViewerRect[]>();
      normalized.forEach(({ pageIndex, rect }) => {
        const existing = grouped.get(pageIndex) ?? [];
        existing.push(rect);
        grouped.set(pageIndex, existing);
      });

      grouped.forEach((segmentRects, pageIndex) => {
        const rect = unionRects(segmentRects);
        if (!rect) {
          return;
        }

        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex,
          rect,
          segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader highlight",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        refs.push({ id, pageIndex });
      });

      highlightRefs.current[documentId] = refs;
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );
    },
    [clearDocumentHighlights, openDocument, projectDocuments],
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
      idMapRef.current.delete(documentId);
      bufferCacheRef.current.delete(documentId);
      fileCacheRef.current.delete(documentId);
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
    selectionRequestRef.current += 1;
    setPendingSelection(null);
    setIsReady(false);
    annotationRef.current = null;
    highlightRefs.current = {};
    idMapRef.current.clear();
    bufferCacheRef.current.clear();
    fileCacheRef.current.clear();
    setViewerState(createViewerState());
  }, [clearSubscriptions, projectId, setPendingSelection]);

  useEffect(() => {
    if (!isReady || hydratedProjectRef.current === projectId) {
      return;
    }
    if (!selectedDocumentIds.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    const bootstrapDocuments = projectDocuments.filter((document) =>
      selectedDocumentIds.includes(document.id),
    );
    if (!bootstrapDocuments.length) {
      return;
    }

    hydratedProjectRef.current = projectId;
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

  useEffect(() => {
    if (
      pendingSelection &&
      !hasOpenViewerDocument(
        viewerState.openDocumentIds,
        pendingSelection.document_id,
        idMapRef.current,
      )
    ) {
      setPendingSelection(null);
    }
  }, [pendingSelection, setPendingSelection, viewerState.openDocumentIds]);

  const value = useMemo(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      isReady,
      onViewerReady,
      openDocument,
      openLocalDocument,
      retryUpload,
      activateDocument,
      closeDocument,
      isDocumentOpen,
      resolveDocumentId,
      highlightDocumentRegions,
      clearDocumentHighlights,
    }),
    [
      activateDocument,
      clearDocumentHighlights,
      closeDocument,
      highlightDocumentRegions,
      isDocumentOpen,
      isReady,
      onViewerReady,
      openDocument,
      openLocalDocument,
      retryUpload,
      resolveDocumentId,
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
