interface LocalUploadOpenScope {
  readonly apiUrl: string;
  readonly projectId: string;
}

interface LocalUploadOpenAttempt {
  readonly resolvedProjectId: string | null;
  readonly scope: LocalUploadOpenScope;
}

interface LocalUploadProjectHandoff {
  readonly projectId: string;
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
  remember: (input: {
    file: File;
    fileName: string;
    projectId: string;
    tempId: string;
  }) => void;
  reportPreviewError: (error: unknown) => void;
  reportProjectResolutionError: (error: unknown) => void;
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
  private handoff: LocalUploadProjectHandoff | null = null;
  private routeCandidate: LocalUploadProjectHandoff | null = null;
  private scope: LocalUploadOpenScope | null = null;

  activate = (): void => {
    if (this.active) return;
    this.active = true;
  };

  reconcileScope = (apiUrl: string, projectId: string): void => {
    if (!this.active) return;
    const normalizedProjectId = normalizeProjectId(projectId);
    const previousScope = this.scope;
    if (
      previousScope?.apiUrl === apiUrl &&
      previousScope.projectId === normalizedProjectId
    ) {
      return;
    }

    const nextScope = Object.freeze({ apiUrl, projectId: normalizedProjectId });
    this.scope = nextScope;
    if (!previousScope) return;

    const handoff = this.handoff;
    const isAuthorizedHandoff =
      previousScope.apiUrl === apiUrl &&
      previousScope.projectId === "" &&
      normalizedProjectId !== "" &&
      handoff?.scope === previousScope &&
      handoff.projectId === normalizedProjectId;

    if (isAuthorizedHandoff) {
      for (const attempt of this.attempts) {
        if (
          attempt.scope !== previousScope ||
          (attempt.resolvedProjectId !== null &&
            attempt.resolvedProjectId !== normalizedProjectId)
        ) {
          this.attempts.delete(attempt);
        }
      }
      this.routeCandidate = null;
      return;
    }

    const isCandidateHandoff =
      previousScope.apiUrl === apiUrl &&
      previousScope.projectId === "" &&
      normalizedProjectId !== "" &&
      handoff === null;

    if (isCandidateHandoff) {
      // Selecting the project can commit the route before the shared project
      // action returns. Keep only unresolved attempts from that empty scope,
      // but do not authorize any continuation until each resolver returns the
      // same project id.
      this.routeCandidate = Object.freeze({
        projectId: normalizedProjectId,
        scope: previousScope,
      });
      for (const attempt of this.attempts) {
        if (
          attempt.scope !== previousScope ||
          attempt.resolvedProjectId !== null
        ) {
          this.attempts.delete(attempt);
        }
      }
      return;
    }

    this.retireAll();
  };

  open = async (
    input: LocalUploadOpenInput,
    ports: LocalUploadOpenOperationPorts,
  ): Promise<void> => {
    let attempt = this.admit(input.apiUrl, input.projectId);
    if (!attempt) return;

    let targetProjectId: string | null;
    try {
      targetProjectId = await ports.getUploadProjectId(input.file);
    } catch (error) {
      if (!this.isCurrent(attempt)) return;
      this.retire(attempt);
      ports.reportProjectResolutionError(error);
      return;
    }

    if (!this.isCurrent(attempt)) return;
    if (!targetProjectId) {
      this.retire(attempt);
      return;
    }

    const resolvedAttempt = this.resolveProject(attempt, targetProjectId);
    if (!resolvedAttempt) return;
    attempt = resolvedAttempt;

    const tempId = ports.createTempId();
    try {
      await ports.openPreview({
        file: input.file,
        fileName: input.file.name,
        tempId,
      });
    } catch (error) {
      if (!this.isCurrent(attempt)) return;
      this.retire(attempt);
      ports.reportPreviewError(error);
      return;
    }

    if (!this.isCurrent(attempt)) return;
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
    this.scope = null;
    this.retireAll();
  };

  private admit(
    apiUrl: string,
    projectId: string,
  ): LocalUploadOpenAttempt | null {
    const scope = this.scope;
    if (
      !this.active ||
      !scope ||
      scope.apiUrl !== apiUrl ||
      scope.projectId !== normalizeProjectId(projectId)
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
    if (!this.isCurrent(attempt)) return null;
    const normalizedProjectId = normalizeProjectId(projectId);
    if (!normalizedProjectId) {
      this.retire(attempt);
      return null;
    }

    const capturedScope = attempt.scope;
    if (capturedScope.projectId) {
      if (capturedScope.projectId !== normalizedProjectId) {
        this.retire(attempt);
        return null;
      }
    } else {
      const handoff = this.handoff;
      if (handoff) {
        if (
          handoff.scope !== capturedScope ||
          handoff.projectId !== normalizedProjectId
        ) {
          this.retire(attempt);
          return null;
        }
      } else if (
        this.scope === capturedScope ||
        (this.routeCandidate?.scope === capturedScope &&
          this.routeCandidate.projectId === normalizedProjectId &&
          this.scope?.apiUrl === capturedScope.apiUrl &&
          this.scope.projectId === normalizedProjectId)
      ) {
        // Only an actual resolver result authorizes siblings captured from the
        // same empty scope. Observing a later route alone never creates this.
        this.handoff = Object.freeze({
          projectId: normalizedProjectId,
          scope: capturedScope,
        });
        this.routeCandidate = null;
      } else {
        this.retire(attempt);
        return null;
      }
    }

    const resolvedAttempt = Object.freeze({
      resolvedProjectId: normalizedProjectId,
      scope: capturedScope,
    });
    this.attempts.delete(attempt);
    this.attempts.add(resolvedAttempt);
    return resolvedAttempt;
  }

  private isCurrent(attempt: LocalUploadOpenAttempt): boolean {
    return this.active && this.attempts.has(attempt);
  }

  private retire(attempt: LocalUploadOpenAttempt): void {
    this.attempts.delete(attempt);
  }

  private retireAll(): void {
    this.attempts.clear();
    this.handoff = null;
    this.routeCandidate = null;
  }
}
