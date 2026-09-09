interface LocalDocumentImportScope {
  readonly projectId: string;
}

interface LocalDocumentImportAttempt {
  readonly resolvedProjectId: string | null;
  readonly scope: LocalDocumentImportScope;
}

export interface LocalDocumentImportPorts {
  createTempId: () => string;
  ensureUploadProjectId: (file: File) => Promise<string | null>;
  hasPreview: (tempId: string) => boolean;
  openPreview: (input: {
    file: File;
    fileName: string;
    tempId: string;
  }) => Promise<void>;
  readCurrentScope: () => LocalDocumentImportScope;
  remember: (
    tempId: string,
    draft: {
      file: File;
      projectId: string;
    },
  ) => void;
  reportPreviewError: (error: unknown) => void;
  reportProjectResolutionError: (error: unknown) => void;
  selectProject: (projectId: string) => Promise<void>;
  startUpload: (input: {
    file: File;
    projectId: string;
    tempId: string;
  }) => void;
}

export interface LocalDocumentImportInput {
  file: File;
  projectId: string;
}

function normalizeProjectId(projectId: string): string {
  return projectId.trim();
}

export class LocalDocumentImportCoordinator {
  private active = true;
  private attempts = new Set<LocalDocumentImportAttempt>();

  activate = (): void => {
    if (this.active) return;
    this.active = true;
  };

  importDocument = async (
    input: LocalDocumentImportInput,
    ports: LocalDocumentImportPorts,
  ): Promise<void> => {
    let attempt = this.admit(input.projectId, ports);
    if (!attempt) return;

    let targetProjectId: string | null;
    try {
      targetProjectId = await ports.ensureUploadProjectId(input.file);
    } catch (error) {
      if (!this.isCurrentAt(attempt, attempt.scope.projectId, ports)) return;
      this.retire(attempt);
      ports.reportProjectResolutionError(error);
      return;
    }

    if (!this.isCurrentAt(attempt, attempt.scope.projectId, ports)) return;
    if (!targetProjectId) {
      this.retire(attempt);
      return;
    }

    targetProjectId = normalizeProjectId(targetProjectId);
    if (
      !targetProjectId ||
      (attempt.scope.projectId && attempt.scope.projectId !== targetProjectId)
    ) {
      this.retire(attempt);
      return;
    }

    if (!attempt.scope.projectId) {
      const resolvedAttempt = this.resolveProject(attempt, targetProjectId);
      if (!resolvedAttempt) return;
      attempt = resolvedAttempt;

      try {
        await ports.selectProject(targetProjectId);
      } catch {
        if (this.isCurrentAt(attempt, targetProjectId, ports)) {
          this.retire(attempt);
        }
        return;
      }

      if (!this.isCurrentAt(attempt, targetProjectId, ports)) return;
    }

    const tempId = ports.createTempId();
    try {
      await ports.openPreview({
        file: input.file,
        fileName: input.file.name,
        tempId,
      });
    } catch (error) {
      if (!this.isCurrentAt(attempt, targetProjectId, ports)) return;
      this.retire(attempt);
      ports.reportPreviewError(error);
      return;
    }

    if (!this.isCurrentAt(attempt, targetProjectId, ports)) return;
    if (!ports.hasPreview(tempId)) {
      this.retire(attempt);
      return;
    }

    ports.remember(tempId, {
      file: input.file,
      projectId: targetProjectId,
    });
    ports.startUpload({
      file: input.file,
      projectId: targetProjectId,
      tempId,
    });
    this.retire(attempt);
  };

  dispose = (): void => {
    if (!this.active) return;
    this.active = false;
    this.retireAll();
  };

  private admit(
    projectId: string,
    ports: LocalDocumentImportPorts,
  ): LocalDocumentImportAttempt | null {
    const scope = Object.freeze({
      projectId: normalizeProjectId(projectId),
    });
    const currentScope = ports.readCurrentScope();
    if (
      !this.active ||
      normalizeProjectId(currentScope.projectId) !== scope.projectId
    ) {
      return null;
    }
    const attempt = Object.freeze({ resolvedProjectId: null, scope });
    this.attempts.add(attempt);
    return attempt;
  }

  private resolveProject(
    attempt: LocalDocumentImportAttempt,
    projectId: string,
  ): LocalDocumentImportAttempt | null {
    if (!this.active || !this.attempts.has(attempt)) return null;

    const resolvedAttempt = Object.freeze({
      resolvedProjectId: projectId,
      scope: attempt.scope,
    });
    this.attempts.delete(attempt);
    this.attempts.add(resolvedAttempt);
    return resolvedAttempt;
  }

  private isCurrentAt(
    attempt: LocalDocumentImportAttempt,
    projectId: string,
    ports: LocalDocumentImportPorts,
  ): boolean {
    if (!this.active || !this.attempts.has(attempt)) return false;
    if (
      attempt.resolvedProjectId !== null &&
      attempt.resolvedProjectId !== projectId
    ) {
      this.retire(attempt);
      return false;
    }
    const currentScope = ports.readCurrentScope();
    if (normalizeProjectId(currentScope.projectId) === projectId) {
      return true;
    }
    this.retire(attempt);
    return false;
  }

  private retire(attempt: LocalDocumentImportAttempt): void {
    this.attempts.delete(attempt);
  }

  private retireAll(): void {
    this.attempts.clear();
  }
}
