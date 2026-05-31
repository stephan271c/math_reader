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
} from "react";
import { PdfAnnotationSubtype } from "@embedpdf/models";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import {
  getDocumentPdfBuffer,
  getProjectByName,
  uploadProjectDocument,
  type DocumentRead,
} from "@/lib/backend-api";
import { isApiErrorCode } from "@/lib/api-errors";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { isDocumentRetryableFailure } from "@/lib/document-status";
import {
  highlightScrollTargetFromRegions,
  regionToHighlightRect,
  unionHighlightRects,
  type HighlightRect,
  type RegionGeometry,
} from "@/lib/pdf-highlights";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  hasOpenViewerDocument,
  upsertViewerDocument,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import { useProject, useSelection } from "@/providers/Project";
import {
  taskToPromise,
  toViewerDocument,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfDocumentErrorEvent,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import { useAnnotationAutosave } from "./pdf-viewer/use-annotation-autosave";
import { useChatAnchors } from "./pdf-viewer/use-chat-anchors";
import { useSelectionResolution } from "./pdf-viewer/use-selection-resolution";
import { useTransientHighlights } from "./pdf-viewer/use-transient-highlights";
import { useViewerDocuments } from "./pdf-viewer/use-viewer-documents";
import { useViewerDocumentGeometry } from "./pdf-viewer/use-viewer-document-geometry";
import type {
  PdfViewerContextType,
  ScrollPageTargetOptions,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";

export type { PdfViewportRect } from "./pdf-viewer/types";

const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());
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

  const {
    clearDocumentCurrentPage,
    currentPageByDocument,
    resetViewerDocuments,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    setViewerState,
    viewerDocumentsRef,
    viewerState,
  } = useViewerDocuments({ scrollRef });
  const [isReady, setIsReady] = useState(false);

  const viewerKey = projectId || "no-project";

  const {
    chatAnchorsByDocument,
    clearChatAnchors,
    clearChatAnchorsForDocument,
    refreshDocumentChatAnchors,
    removeChatAnchorsForThread,
  } = useChatAnchors({ apiUrl, idMapRef });

  const {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
  } = useTransientHighlights({ annotationRef, idMapRef });

  const {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave,
  } = useAnnotationAutosave({
    annotationRef,
    apiUrl,
    clearDocumentHighlights,
    exportRef,
    highlightRefs,
    idMapRef,
    restoreDocumentHighlights,
    setViewerState,
    viewerDocumentsRef,
  });

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe: () => void) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const scrollDocumentToPage = useCallback(
    (
      documentId: string,
      pageIndex: number,
      options?: ScrollPageTargetOptions,
    ) => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      const scope = scroll.forDocument?.(documentId) ?? scroll;
      scope.scrollToPage({
        pageNumber: pageIndex + 1,
        pageCoordinates: options?.pageCoordinates,
        behavior: "smooth",
        alignX: options?.alignX ?? 50,
        alignY: options?.alignY ?? 50,
      });
    },
    [],
  );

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

    setViewerState((current) => {
      openDocuments.forEach((document) => {
        const existing = current.documents[document.id];
        nextState = upsertViewerDocument(nextState, {
          ...toViewerDocument(document),
          uploadStatus: existing?.uploadStatus,
          annotationSaveStatus: existing?.annotationSaveStatus,
          annotationRevision: existing?.annotationRevision,
        });
      });
      return nextState;
    });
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
  }, [
    projectId,
    selectedDocumentIds.length,
    setSelectedDocumentIds,
    setViewerState,
  ]);

  const syncResolvedDocumentSelection = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    setSelectedDocumentIds(
      docManager.getDocumentOrder().map((id) => idMapRef.current.get(id) ?? id),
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
    [setViewerState],
  );

  const {
    cancelPendingSelectionRequests,
    clearPendingSelectionForDocument,
    syncPendingSelection,
  } = useSelectionResolution({
    apiUrl,
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    idMapRef,
    setPendingSelection,
    viewerDocumentsRef,
  });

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
      scrollRef.current =
        (
          registry.getPlugin("scroll") as {
            provides(): ScrollCapability;
          } | null
        )?.provides() ?? null;
      viewportRef.current =
        (
          registry.getPlugin("viewport") as {
            provides(): ViewportCapability;
          } | null
        )?.provides() ?? null;
      exportRef.current =
        (
          registry.getPlugin("export") as {
            provides(): ExportCapability;
          } | null
        )?.provides() ?? null;

      const annotationCapability = annotationRef.current;
      const scrollCapability = scrollRef.current;
      const unsubscribeAnnotation = annotationCapability?.onAnnotationEvent?.(
        (event) => {
          if (event.type === "loaded") return;
          const custom =
            event.annotation?.custom ?? event.annotation?.object?.custom;
          if (custom?.transient) return;
          const eventDocumentId =
            event.documentId ?? docManagerRef.current?.getActiveDocumentId();
          if (!eventDocumentId) return;
          scheduleAnnotationAutosave(eventDocumentId);
        },
      );
      const unsubscribePageChange = scrollCapability?.onPageChange?.(
        (event) => {
          setDocumentCurrentPage(event.documentId, event.pageNumber);
        },
      );
      const unsubscribeLayoutReady = scrollCapability?.onLayoutReady?.(
        (event) => {
          setDocumentCurrentPage(event.documentId, event.pageNumber);
        },
      );

      unsubscribeRef.current = [
        docManager.onDocumentOpened((document) => {
          syncFromManager();
          seedDocumentCurrentPage(document.id);
        }),
        docManager.onDocumentClosed((documentId) => {
          clearPendingSelectionForDocument(documentId);
          clearDocumentHighlights(documentId);
          clearAnnotationAutosaveState(documentId);
          clearDocumentCurrentPage(documentId);
          setViewerState((current) =>
            applyViewerClosedDocument(current, documentId),
          );
          clearChatAnchorsForDocument(documentId);
          syncFromManager();
        }),
        docManager.onActiveDocumentChanged(() => {
          syncFromManager();
          seedDocumentCurrentPage(docManager.getActiveDocumentId());
        }),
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
        ...(unsubscribeAnnotation ? [unsubscribeAnnotation] : []),
        ...(unsubscribePageChange ? [unsubscribePageChange] : []),
        ...(unsubscribeLayoutReady ? [unsubscribeLayoutReady] : []),
      ];

      syncFromManager();
      seedDocumentCurrentPage(docManager.getActiveDocumentId());
    },
    [
      clearDocumentHighlights,
      clearAnnotationAutosaveState,
      clearChatAnchorsForDocument,
      clearDocumentCurrentPage,
      clearPendingSelectionForDocument,
      clearSubscriptions,
      registerDocumentError,
      scheduleAnnotationAutosave,
      seedDocumentCurrentPage,
      setDocumentCurrentPage,
      setViewerState,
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
        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: document.title,
            documentId: document.id,
            autoActivate: true,
          }),
        );
        syncFromManager();
        await refreshDocumentChatAnchors(document.id);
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
    [
      apiUrl,
      refreshDocumentChatAnchors,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
    ],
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
              if (isApiErrorCode(error, "project_name_conflict")) {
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

        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: file.name,
            documentId: tempId,
            autoActivate: true,
          }),
        );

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
            void refreshDocumentChatAnchors(tempId);
            if (hasPendingAnnotationSave(tempId)) {
              scheduleAnnotationAutosave(tempId);
            }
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
      hasPendingAnnotationSave,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setSelectedDocumentIds,
      setViewerState,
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
          void refreshDocumentChatAnchors(viewerDocumentId);
          if (hasPendingAnnotationSave(viewerDocumentId)) {
            scheduleAnnotationAutosave(viewerDocumentId);
          }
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
      hasPendingAnnotationSave,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setViewerState,
      syncResolvedDocumentSelection,
    ],
  );

  const resolveDocumentId = useCallback(
    (viewerId: string): string => idMapRef.current.get(viewerId) ?? viewerId,
    [],
  );

  const {
    getPageContentBounds,
    getPageRectContentPosition,
    subscribeToPdfViewportChanges,
  } = useViewerDocumentGeometry({ scrollRef, viewportRef });

  const highlightDocumentRegions = useCallback(
    async (
      documentId: string,
      regions: RegionGeometry[],
      options?: { pageIndices?: number[] },
    ) => {
      const docManager = docManagerRef.current;
      const annotation = annotationRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const normalized = regions
        .map((region) => ({
          pageIndex: region.page_index,
          rect: regionToHighlightRect(region),
        }))
        .filter(
          (
            item,
          ): item is {
            pageIndex: number;
            rect: HighlightRect;
          } =>
            item.rect !== null &&
            Number.isInteger(item.pageIndex) &&
            item.pageIndex >= 0,
        );

      const scrollTarget = highlightScrollTargetFromRegions(regions);
      const firstPageIndex =
        scrollTarget?.pageIndex ??
        options?.pageIndices?.find((pageIndex) => Number.isInteger(pageIndex));
      const scrollTargetOptions = scrollTarget
        ? {
            pageCoordinates: scrollTarget.pageCoordinates,
            alignX: 50,
            alignY: 20,
          }
        : undefined;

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
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );

      if (!normalized.length) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(documentId, firstPageIndex, scrollTargetOptions);
          toast.warning("No usable highlight geometry was available.");
          return;
        }
        toast.error("No usable highlight geometry was available.");
        return;
      }

      if (!annotation) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(documentId, firstPageIndex, scrollTargetOptions);
        }
        toast.error("PDF annotations are still initializing.");
        return;
      }

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, HighlightRect[]>();
      normalized.forEach(({ pageIndex, rect }) => {
        const existing = grouped.get(pageIndex) ?? [];
        existing.push(rect);
        grouped.set(pageIndex, existing);
      });

      grouped.forEach((segmentRects, pageIndex) => {
        const rect = unionHighlightRects(segmentRects);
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
        refs.push({ id, pageIndex, rect, segmentRects });
      });

      highlightRefs.current[documentId] = refs;
      if (process.env.NODE_ENV !== "production") {
        (
          window as typeof window & {
            __mathReaderLastHighlight?: {
              documentId: string;
              refCount: number;
            };
          }
        ).__mathReaderLastHighlight = {
          documentId,
          refCount: refs.length,
        };
      }
      if (firstPageIndex !== undefined) {
        scrollDocumentToPage(documentId, firstPageIndex, scrollTargetOptions);
      }
    },
    [
      clearDocumentHighlights,
      highlightRefs,
      openDocument,
      projectDocuments,
      scrollDocumentToPage,
      setViewerState,
    ],
  );

  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      docManager.setActiveDocument(documentId);
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );
    },
    [setViewerState],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      await taskToPromise(docManager.closeDocument(documentId));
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
    clearAutosaveTimers();
    docManagerRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    openingRef.current.clear();
    hydratedProjectRef.current = null;
    cancelPendingSelectionRequests();
    setPendingSelection(null);
    setIsReady(false);
    annotationRef.current = null;
    clearHighlightState();
    idMapRef.current.clear();
    bufferCacheRef.current.clear();
    fileCacheRef.current.clear();
    clearChatAnchors();
    resetViewerDocuments();
  }, [
    cancelPendingSelectionRequests,
    clearChatAnchors,
    clearAutosaveTimers,
    clearHighlightState,
    clearSubscriptions,
    projectId,
    resetViewerDocuments,
    setPendingSelection,
  ]);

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
      clearAutosaveTimers();
    },
    [clearAutosaveTimers, clearSubscriptions],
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
      currentPageByDocument,
      chatAnchorsByDocument,
      isReady,
      onViewerReady,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      openDocument,
      openLocalDocument,
      retryUpload,
      activateDocument,
      closeDocument,
      isDocumentOpen,
      resolveDocumentId,
      setDocumentCurrentPage,
      getPageRectContentPosition,
      getPageContentBounds,
      subscribeToPdfViewportChanges,
      highlightDocumentRegions,
      clearDocumentHighlights,
    }),
    [
      activateDocument,
      chatAnchorsByDocument,
      clearDocumentHighlights,
      closeDocument,
      currentPageByDocument,
      getPageContentBounds,
      getPageRectContentPosition,
      highlightDocumentRegions,
      isDocumentOpen,
      isReady,
      onViewerReady,
      openDocument,
      openLocalDocument,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      retryUpload,
      resolveDocumentId,
      setDocumentCurrentPage,
      subscribeToPdfViewportChanges,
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
