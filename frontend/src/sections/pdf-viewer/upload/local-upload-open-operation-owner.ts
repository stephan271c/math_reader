interface LocalUploadOpenScope {
  readonly apiUrl: string;
  readonly projectId: string;
}

interface LocalUploadOpenAttempt {
  readonly resolvedProjectId: string | null;
  readonly scope: LocalUploadOpenScope;
}

export interface LocalUploadOpenOperationPorts {
  createTempId: () => string;
  getUploadProjectId: (file: File) => Promise<string | null>;
  hasPreview: (tempId: string) => boolean;
  openPreview: (input: {
    file: File;
    fileName: string;
    tempId: string;
  }) => Promise<void>;
  readCurrentScope: () => LocalUploadOpenScope;
  remember: (input: {
    file: File;
    fileName: string;
    projectId: string;
    tempId: string;
  }) => void;
  reportPreviewError: (error: unknown) => void;
  reportProjectResolutionError: (error: unknown) => void;
  selectProject: (projectId: string) => Promise<void>;
  startUpload: (input: {
    file: File;
    projectId: string;
    tempId: string;
  }) => void;
}

export interface LocalUploadOpenInput {
  apiUrl: string;
  file: File;
  projectId: string;
}

function normalizeProjectId(projectId: string): string {
  return projectId.trim();
}

export class LocalUploadOpenOperationOwner {
  private active = true;
  private attempts = new Set<LocalUploadOpenAttempt>();

  activate = (): void => {
    if (this.active) return;
    this.active = true;
  };

  open = async (
    input: LocalUploadOpenInput,
    ports: LocalUploadOpenOperationPorts,
  ): Promise<void> => {
    let attempt = this.admit(input.apiUrl, input.projectId, ports);
    if (!attempt) return;

    let targetProjectId: string | null;
    try {
      targetProjectId = await ports.getUploadProjectId(input.file);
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

    ports.remember({
      file: input.file,
      fileName: input.file.name,
      projectId: targetProjectId,
      tempId,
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
    apiUrl: string,
    projectId: string,
    ports: LocalUploadOpenOperationPorts,
  ): LocalUploadOpenAttempt | null {
    const scope = Object.freeze({
      apiUrl,
      projectId: normalizeProjectId(projectId),
    });
    const currentScope = ports.readCurrentScope();
    if (
      !this.active ||
      currentScope.apiUrl !== scope.apiUrl ||
      normalizeProjectId(currentScope.projectId) !== scope.projectId
    ) {
      return null;
    }
    const attempt = Object.freeze({ resolvedProjectId: null, scope });
    this.attempts.add(attempt);
    return attempt;
  }

  private resolveProject(
    attempt: LocalUploadOpenAttempt,
    projectId: string,
  ): LocalUploadOpenAttempt | null {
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
    attempt: LocalUploadOpenAttempt,
    projectId: string,
    ports: LocalUploadOpenOperationPorts,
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
    if (
      currentScope.apiUrl === attempt.scope.apiUrl &&
      normalizeProjectId(currentScope.projectId) === projectId
    ) {
      return true;
    }
    this.retire(attempt);
    return false;
  }

  private retire(attempt: LocalUploadOpenAttempt): void {
    this.attempts.delete(attempt);
  }

  private retireAll(): void {
    this.attempts.clear();
  }
}
