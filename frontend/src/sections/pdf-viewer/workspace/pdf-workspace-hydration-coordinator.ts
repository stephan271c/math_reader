import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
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
  document: DocumentRead;
  options: Readonly<OpenDocumentOptions>;
}>;

export type PdfWorkspaceHydrationTarget = Readonly<{
  kind: "target";
  targetKey: string;
  apiUrl: string;
  projectId: string;
  threadId: string | null;
  hydrationScopeKey: string;
  source: "route" | "project-workspace" | "thread-workspace";
  documents: readonly PdfWorkspaceHydrationDocument[];
  desiredDocumentIds: readonly string[];
  desiredActiveDocumentId: string | null;
  closeExtraViewerDocuments: boolean;
}>;

export type PdfWorkspaceHydrationDesiredState =
  | Readonly<{ kind: "pending"; hydrationScopeKey: string }>
  | PdfWorkspaceHydrationTarget;

export type PdfWorkspaceHydrationViewerSnapshot = Readonly<{
  viewerState: ViewerState;
  currentPageByDocument: Readonly<Record<string, number>>;
}>;

export type PdfWorkspaceHydrationFailure = Readonly<{
  type: "close-failed" | "open-failed" | "activate-failed";
  targetKey: string;
  error: unknown;
  viewerDocumentId?: string;
  backendDocumentId?: string;
}>;

export type PdfWorkspaceHydrationPorts = Readonly<{
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  openViewerDocumentIdForBackendId: (
    backendDocumentId: string,
  ) => string | null;
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  activateDocument: (viewerDocumentId: string) => void;
  reportFailure: (failure: PdfWorkspaceHydrationFailure) => void;
}>;

type CloseOperation = Readonly<{
  type: "close";
  viewerDocumentId: string;
}>;

type OpenOperation = Readonly<{
  type: "open";
  hydrationDocument: PdfWorkspaceHydrationDocument;
}>;

type ActivateOperation = Readonly<{
  type: "activate";
  backendDocumentId: string;
  viewerDocumentId: string;
}>;

type HydrationOperation = CloseOperation | OpenOperation | ActivateOperation;

function operationFailureType(
  operation: HydrationOperation,
): PdfWorkspaceHydrationFailure["type"] {
  switch (operation.type) {
    case "close":
      return "close-failed";
    case "open":
      return "open-failed";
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
  private readonly failedTargets = new Map<string, unknown>();
  private readonly listeners = new Set<() => void>();
  private snapshot = IDLE_PDF_WORKSPACE_HYDRATION_STATUS;
  private draining = false;
  private disposed = false;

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

    const admittedTarget = { ...desiredState };
    this.desiredState = admittedTarget;
    if (this.failedTargets.has(desiredState.targetKey)) {
      const failedError = this.failedTargets.get(desiredState.targetKey);
      this.publish({
        status: "failed",
        targetKey: desiredState.targetKey,
        error: failedError,
      });
      return;
    }
    this.publish({ status: "reconciling", targetKey: desiredState.targetKey });
    this.startDrain();
  };

  readonly retryFailedTarget = (expectedTargetKey: string): boolean => {
    if (
      this.disposed ||
      this.desiredState?.kind !== "target" ||
      this.desiredState.targetKey !== expectedTargetKey ||
      !this.failedTargets.delete(expectedTargetKey)
    ) {
      return false;
    }
    this.publish({ status: "reconciling", targetKey: expectedTargetKey });
    this.startDrain();
    return true;
  };

  readonly dispose = (): void => {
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

  private backendDocumentIdForViewerId(
    viewerDocumentId: string,
  ): string | null {
    return this.ports.backendDocumentIdForViewerId(viewerDocumentId);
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

  private documentIsSatisfied(
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
    hydrationDocument: PdfWorkspaceHydrationDocument,
  ): boolean {
    const viewerDocumentId = this.openViewerDocumentId(
      snapshot,
      hydrationDocument.document.id,
    );
    if (!viewerDocumentId) return false;
    const initialPageNumber = hydrationDocument.options.initialPageNumber;
    return (
      initialPageNumber === undefined ||
      snapshot.currentPageByDocument[viewerDocumentId] === initialPageNumber
    );
  }

  private extraViewerDocument(
    target: PdfWorkspaceHydrationTarget,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): string | null {
    if (!target.closeExtraViewerDocuments) return null;
    const desiredDocumentIds = new Set(target.desiredDocumentIds);
    return (
      snapshot.viewerState.openDocumentIds.find((viewerDocumentId) => {
        const backendDocumentId =
          this.backendDocumentIdForViewerId(viewerDocumentId);
        return !backendDocumentId || !desiredDocumentIds.has(backendDocumentId);
      }) ?? null
    );
  }

  private targetIsSatisfied(
    target: PdfWorkspaceHydrationTarget,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): boolean {
    if (this.extraViewerDocument(target, snapshot)) return false;
    if (
      target.documents.some(
        (document) => !this.documentIsSatisfied(snapshot, document),
      )
    ) {
      return false;
    }
    if (!target.desiredActiveDocumentId) return true;
    const activeViewerDocumentId = snapshot.viewerState.activeDocumentId;
    return Boolean(
      activeViewerDocumentId &&
      this.backendDocumentIdForViewerId(activeViewerDocumentId) ===
        target.desiredActiveDocumentId,
    );
  }

  private nextOperation(
    target: PdfWorkspaceHydrationTarget,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): HydrationOperation | null {
    const extraViewerDocumentId = this.extraViewerDocument(target, snapshot);
    if (extraViewerDocumentId) {
      return { type: "close", viewerDocumentId: extraViewerDocumentId };
    }
    const hydrationDocument = target.documents.find(
      (document) => !this.documentIsSatisfied(snapshot, document),
    );
    if (hydrationDocument) return { type: "open", hydrationDocument };
    if (target.desiredActiveDocumentId) {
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
    }
    return null;
  }

  private operationIsSatisfied(
    operation: HydrationOperation,
    snapshot: PdfWorkspaceHydrationViewerSnapshot,
  ): boolean {
    switch (operation.type) {
      case "close":
        return !snapshot.viewerState.openDocumentIds.includes(
          operation.viewerDocumentId,
        );
      case "open":
        return this.documentIsSatisfied(snapshot, operation.hydrationDocument);
      case "activate":
        return Boolean(
          snapshot.viewerState.activeDocumentId &&
          this.backendDocumentIdForViewerId(
            snapshot.viewerState.activeDocumentId,
          ) === operation.backendDocumentId,
        );
    }
  }

  private failCurrentTarget(
    target: PdfWorkspaceHydrationTarget,
    operation: HydrationOperation,
    error: unknown,
  ): void {
    if (!this.isCurrent(target)) return;
    this.failedTargets.set(target.targetKey, error);
    this.publish({ status: "failed", targetKey: target.targetKey, error });
    this.ports.reportFailure({
      type: operationFailureType(operation),
      targetKey: target.targetKey,
      error,
      ...(operation.type === "close" || operation.type === "activate"
        ? { viewerDocumentId: operation.viewerDocumentId }
        : {}),
      ...(operation.type === "open"
        ? { backendDocumentId: operation.hydrationDocument.document.id }
        : operation.type === "activate"
          ? { backendDocumentId: operation.backendDocumentId }
          : {}),
    });
  }

  private async drain(): Promise<void> {
    while (!this.disposed) {
      const target = this.desiredState;
      if (target?.kind !== "target") return;
      if (this.failedTargets.has(target.targetKey)) return;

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
        if (operation.type === "close") {
          await this.ports.closeDocument(operation.viewerDocumentId);
        } else if (operation.type === "open") {
          await this.ports.openDocument(
            operation.hydrationDocument.document,
            operation.hydrationDocument.options,
          );
        } else {
          this.ports.activateDocument(operation.viewerDocumentId);
        }
      } catch (error) {
        commandError = error;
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

      if (operation.type === "activate") {
        if (this.targetIsSatisfied(target, after)) {
          this.publish({ status: "hydrated", targetKey: target.targetKey });
          return;
        }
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
