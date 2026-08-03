import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

export type PdfWorkspaceHydrationStatus =
  | Readonly<{ status: "idle" }>
  | Readonly<{ status: "reconciling"; targetKey: string }>
  | Readonly<{ status: "hydrated"; targetKey: string }>
  | Readonly<{
      status: "failed";
      targetKey: string;
      error: unknown;
    }>;

export const IDLE_PDF_WORKSPACE_HYDRATION_STATUS: PdfWorkspaceHydrationStatus =
  Object.freeze({ status: "idle" });

export function getPdfWorkspaceHydrationServerSnapshot(): PdfWorkspaceHydrationStatus {
  return IDLE_PDF_WORKSPACE_HYDRATION_STATUS;
}

export type PdfWorkspaceHydrationDocument = Readonly<{
  document: ProjectDocumentSummaryRead;
  options: Readonly<OpenDocumentOptions>;
}>;

export type PdfWorkspaceHydrationTarget = Readonly<{
  kind: "target";
  targetKey: string;
  scope: VisibleWorkspaceScope;
  source: "route" | "project-workspace" | "thread-workspace";
  documents: readonly PdfWorkspaceHydrationDocument[];
  desiredActiveDocumentId: string | null;
}>;

export type PdfWorkspaceHydrationDesiredState =
  | Readonly<{ kind: "pending"; scope: VisibleWorkspaceScope }>
  | PdfWorkspaceHydrationTarget;

export type PdfWorkspaceHydrationViewerSnapshot = Readonly<{
  viewerState: ViewerState;
  currentPageByDocument: Readonly<Record<string, number>>;
}>;

export type PdfWorkspaceHydrationFailure = Readonly<{
  type: "open-failed" | "page-failed" | "activate-failed";
  targetKey: string;
  error: unknown;
  viewerDocumentId?: string;
  backendDocumentId?: string;
}>;

export type PdfWorkspaceHydrationPorts = Readonly<{
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  openViewerDocumentIdForBackendId: (
    backendDocumentId: string,
  ) => string | null;
  openDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  activateDocument: (viewerDocumentId: string) => void;
  reportFailure: (failure: PdfWorkspaceHydrationFailure) => void;
}>;

type OpenOperation = Readonly<{
  type: "open";
  hydrationDocument: PdfWorkspaceHydrationDocument;
}>;

type RestorePageOperation = Readonly<{
  type: "restore-page";
  hydrationDocument: PdfWorkspaceHydrationDocument;
  pageNumber: number;
  viewerDocumentId: string;
}>;

type ActivateOperation = Readonly<{
  type: "activate";
  backendDocumentId: string;
  viewerDocumentId: string;
}>;

type HydrationOperation =
  OpenOperation | RestorePageOperation | ActivateOperation;

function operationFailureType(
  operation: HydrationOperation,
): PdfWorkspaceHydrationFailure["type"] {
  switch (operation.type) {
    case "open":
      return "open-failed";
    case "restore-page":
      return "page-failed";
    case "activate":
      return "activate-failed";
  }
}

function ineffectiveOperationError(operation: HydrationOperation): Error {
  return new Error(
    `PDF workspace hydration ${operation.type} command did not change viewer state.`,
  );
}

export class PdfWorkspaceHydrationCoordinator {
  private desiredState: PdfWorkspaceHydrationDesiredState | null = null;
  private readonly listeners = new Set<() => void>();
  private snapshot = IDLE_PDF_WORKSPACE_HYDRATION_STATUS;
  private draining = false;
  private disposed = false;
  private activeOperationAbortController: AbortController | null = null;

  constructor(private ports: PdfWorkspaceHydrationPorts) {}

  readonly getSnapshot = (): PdfWorkspaceHydrationStatus => this.snapshot;

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  readonly updatePorts = (ports: PdfWorkspaceHydrationPorts): void => {
    if (!this.disposed) this.ports = ports;
  };

  readonly offerDesiredState = (
    desiredState: PdfWorkspaceHydrationDesiredState,
  ): void => {
    if (this.disposed) return;

    if (desiredState.kind === "pending") {
      this.abortActiveOperation();
      this.desiredState = desiredState;
      this.publish(IDLE_PDF_WORKSPACE_HYDRATION_STATUS);
      return;
    }

    if (
      this.desiredState?.kind === "target" &&
      this.desiredState.targetKey === desiredState.targetKey
    ) {
      return;
    }

    this.abortActiveOperation();
    const admittedTarget = { ...desiredState };
    this.desiredState = admittedTarget;
    this.publish({ status: "reconciling", targetKey: desiredState.targetKey });
    this.startDrain();
  };

  readonly retryFailedTarget = (expectedTargetKey: string): boolean => {
    if (
      this.disposed ||
      this.desiredState?.kind !== "target" ||
      this.desiredState.targetKey !== expectedTargetKey ||
      this.snapshot.status !== "failed" ||
      this.snapshot.targetKey !== expectedTargetKey
    ) {
      return false;
    }
    this.publish({ status: "reconciling", targetKey: expectedTargetKey });
    this.startDrain();
    return true;
  };

  readonly dispose = (): void => {
    this.abortActiveOperation();
    this.disposed = true;
    this.desiredState = null;
    this.listeners.clear();
  };

  readonly reactivate = (): void => {
    if (!this.disposed) return;
    this.disposed = false;
    this.snapshot = IDLE_PDF_WORKSPACE_HYDRATION_STATUS;
  };

  private publish(snapshot: PdfWorkspaceHydrationStatus): void {
    if (this.disposed) return;
    if (
      this.snapshot.status === snapshot.status &&
      (snapshot.status === "idle" ||
        (this.snapshot.status !== "idle" &&
          this.snapshot.targetKey === snapshot.targetKey &&
          (snapshot.status !== "failed" ||
            (this.snapshot.status === "failed" &&
              this.snapshot.error === snapshot.error))))
    ) {
      return;
    }
    this.snapshot = snapshot;
    [...this.listeners].forEach((listener) => listener());
  }

  private abortActiveOperation(): void {
    this.activeOperationAbortController?.abort();
    this.activeOperationAbortController = null;
  }

  private startDrain(): void {
    if (this.draining || this.disposed) return;
    this.draining = true;
    void this.drain().finally(() => {
      this.draining = false;
      if (
        !this.disposed &&
        this.desiredState?.kind === "target" &&
        this.snapshot.status === "reconciling"
      ) {
        this.startDrain();
      }
    });
  }

  private isCurrent(target: PdfWorkspaceHydrationTarget): boolean {
    return !this.disposed && this.desiredState === target;
  }

  private openViewerDocumentId(
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
    backendDocumentId: string,
  ): string | null {
    const resolved =
      this.ports.openViewerDocumentIdForBackendId(backendDocumentId);
    return resolved && snapshot.viewerState.openDocumentIds.includes(resolved)
      ? resolved
      : null;
  }

  private documentIsOpen(
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
    hydrationDocument: PdfWorkspaceHydrationDocument,
  ): boolean {
    return Boolean(
      this.openViewerDocumentId(snapshot, hydrationDocument.document.id),
    );
  }

  private activeHydrationDocument(
    target: PdfWorkspaceHydrationTarget,
  ): PdfWorkspaceHydrationDocument | null {
    if (!target.desiredActiveDocumentId) return null;
    return (
      target.documents.find(
        ({ document }) => document.id === target.desiredActiveDocumentId,
      ) ?? null
    );
  }

  private targetIsSatisfied(
    target: PdfWorkspaceHydrationTarget,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): boolean {
    if (
      target.documents.some(
        (document) => !this.documentIsOpen(snapshot, document),
      )
    ) {
      return false;
    }
    if (!target.desiredActiveDocumentId) return true;
    const hydrationDocument = this.activeHydrationDocument(target);
    if (!hydrationDocument) return false;
    const viewerDocumentId = this.openViewerDocumentId(
      snapshot,
      target.desiredActiveDocumentId,
    );
    if (!viewerDocumentId) return false;
    const desiredPageNumber = hydrationDocument.options.initialPageNumber;
    return (
      snapshot.viewerState.activeDocumentId === viewerDocumentId &&
      (desiredPageNumber === undefined ||
        snapshot.currentPageByDocument[viewerDocumentId] === desiredPageNumber)
    );
  }

  private nextOperation(
    target: PdfWorkspaceHydrationTarget,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): HydrationOperation | null {
    const hydrationDocument = target.documents.find(
      (document) => !this.documentIsOpen(snapshot, document),
    );
    if (hydrationDocument) return { type: "open", hydrationDocument };
    if (target.desiredActiveDocumentId) {
      const activeHydrationDocument = this.activeHydrationDocument(target);
      const viewerDocumentId = this.openViewerDocumentId(
        snapshot,
        target.desiredActiveDocumentId,
      );
      if (
        viewerDocumentId &&
        snapshot.viewerState.activeDocumentId !== viewerDocumentId
      ) {
        return {
          type: "activate",
          backendDocumentId: target.desiredActiveDocumentId,
          viewerDocumentId,
        };
      }
      const desiredPageNumber =
        activeHydrationDocument?.options.initialPageNumber;
      if (
        activeHydrationDocument &&
        viewerDocumentId &&
        desiredPageNumber !== undefined &&
        snapshot.currentPageByDocument[viewerDocumentId] !== desiredPageNumber
      ) {
        return {
          type: "restore-page",
          hydrationDocument: activeHydrationDocument,
          pageNumber: desiredPageNumber,
          viewerDocumentId,
        };
      }
    }
    return null;
  }

  private operationIsSatisfied(
    operation: HydrationOperation,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): boolean {
    switch (operation.type) {
      case "open":
        return this.documentIsOpen(snapshot, operation.hydrationDocument);
      case "restore-page":
        return (
          snapshot.currentPageByDocument[operation.viewerDocumentId] ===
          operation.pageNumber
        );
      case "activate":
        return (
          snapshot.viewerState.activeDocumentId === operation.viewerDocumentId
        );
    }
  }

  private failCurrentTarget(
    target: PdfWorkspaceHydrationTarget,
    operation: HydrationOperation,
    error: unknown,
  ): void {
    if (!this.isCurrent(target)) return;
    this.publish({ status: "failed", targetKey: target.targetKey, error });
    this.ports.reportFailure({
      type: operationFailureType(operation),
      targetKey: target.targetKey,
      error,
      ...(operation.type === "restore-page" || operation.type === "activate"
        ? { viewerDocumentId: operation.viewerDocumentId }
        : {}),
      ...(operation.type === "open"
        ? { backendDocumentId: operation.hydrationDocument.document.id }
        : operation.type === "restore-page"
          ? {
              backendDocumentId: operation.hydrationDocument.document.id,
            }
          : operation.type === "activate"
            ? { backendDocumentId: operation.backendDocumentId }
            : {}),
    });
  }

  private async drain(): Promise<void> {
    while (!this.disposed) {
      const target = this.desiredState;
      if (target?.kind !== "target") return;
      if (
        this.snapshot.status === "failed" &&
        this.snapshot.targetKey === target.targetKey
      ) {
        return;
      }

      const before = this.ports.getViewerSnapshot();
      if (this.targetIsSatisfied(target, before)) {
        if (this.isCurrent(target)) {
          this.publish({ status: "hydrated", targetKey: target.targetKey });
        }
        return;
      }

      const operation = this.nextOperation(target, before);
      if (!operation) {
        this.failCurrentTarget(
          target,
          {
            type: "activate",
            backendDocumentId: target.desiredActiveDocumentId ?? "",
            viewerDocumentId: target.desiredActiveDocumentId ?? "",
          },
          new Error(
            "PDF workspace hydration could not plan its next operation.",
          ),
        );
        return;
      }

      let commandError: unknown;
      try {
        if (operation.type === "open" || operation.type === "restore-page") {
          const abortController = new AbortController();
          this.activeOperationAbortController = abortController;
          await this.ports.openDocument(
            operation.hydrationDocument.document,
            operation.hydrationDocument.options,
            abortController.signal,
          );
          if (this.activeOperationAbortController === abortController) {
            this.activeOperationAbortController = null;
          }
        } else {
          this.ports.activateDocument(operation.viewerDocumentId);
        }
      } catch (error) {
        commandError = error;
        this.activeOperationAbortController = null;
      }

      const after = this.ports.getViewerSnapshot();
      if (!this.isCurrent(target)) continue;

      if (!this.operationIsSatisfied(operation, after)) {
        this.failCurrentTarget(
          target,
          operation,
          commandError ?? ineffectiveOperationError(operation),
        );
        return;
      }
    }
  }
}
