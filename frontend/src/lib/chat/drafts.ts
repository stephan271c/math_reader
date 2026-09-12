import type { PdfChatMessage } from "@/lib/chat/types";
import {
  cloneThreadWorkspacePayload,
  type ThreadWorkspacePayload,
} from "@/lib/workspace/thread-state";

export const MAX_CHAT_ANNOTATIONS = 32;
export const MAX_CHAT_ANNOTATION_QUOTE_CODE_POINTS = 50_000;
export const MAX_ATTACHMENT_COMMENT_CODE_POINTS = 20_000;

/** Offsets count UTF-16 units in the selectable text of one rendered text part. */
export type ChatAnnotationLocator = Readonly<{
  body_index: number;
  start: number;
  end: number;
}>;

export type AnnotationSource =
  | Readonly<{ source_role: "assistant"; source_message_id: string }>
  | Readonly<{
      source_role: "artifact";
      source_artifact_id: string;
      source_filename: string;
      source_updated_at: string;
    }>;

export type ChatAnnotation = AnnotationSource &
  Readonly<{
    id: string;
    selected_text: string;
    comment?: string | null;
    locator: ChatAnnotationLocator;
  }>;

export function annotationSource(entry: AnnotationSource): AnnotationSource {
  return entry.source_role === "artifact"
    ? {
        source_role: "artifact",
        source_artifact_id: entry.source_artifact_id,
        source_filename: entry.source_filename,
        source_updated_at: entry.source_updated_at,
      }
    : { source_role: "assistant", source_message_id: entry.source_message_id };
}

export function annotationSourceKey(source: AnnotationSource): string {
  return source.source_role === "artifact"
    ? `artifact:${source.source_artifact_id}:${source.source_updated_at}`
    : `assistant:${source.source_message_id}`;
}

export type PendingChatAnnotation = ChatAnnotation &
  Readonly<{
    /** Defined means the editor still needs confirmation, including reopened comments. */
    commentBuffer?: string;
    submissionId?: string;
  }>;

export type ChatDraftScope = Readonly<{ projectId: string; draftId: string }>;
type PendingThreadCreation = Readonly<{
  creationToken: string;
  title: string;
  workspaceState: ThreadWorkspacePayload;
}>;
type CapturedSubmission = Readonly<{
  id: string;
  text: string;
  promptRevision: number;
  annotationIds: readonly string[];
  selections: readonly Readonly<{
    document_id: string;
    text: string;
    selected_text?: string | null;
    comment?: string | null;
  }>[];
  baselineMessageIds: readonly string[];
}>;

export type ChatDraftSnapshot = Readonly<{
  prompt: string;
  promptRevision: number;
  annotations: readonly PendingChatAnnotation[];
  pendingSubmissions: readonly CapturedSubmission[];
  creation?: PendingThreadCreation;
}>;

export const EMPTY_CHAT_DRAFT: ChatDraftSnapshot = Object.freeze({
  prompt: "",
  promptRevision: 0,
  annotations: [],
  pendingSubmissions: [],
});
const STORAGE_KEY = "math-reader:chat-drafts:v1";
type StoredDrafts = {
  version: 1;
  localIds: Record<string, string>;
  drafts: Record<string, ChatDraftSnapshot>;
};

function key(scope: ChatDraftScope): string {
  return JSON.stringify([scope.projectId, scope.draftId]);
}

function withinLimit(text: string, limit: number): boolean {
  let length = 0;
  for (const _character of text) if (++length > limit) return false;
  return true;
}

function annotationSnapshot(entry: ChatAnnotation): ChatAnnotation {
  return {
    id: entry.id,
    ...annotationSource(entry),
    selected_text: entry.selected_text,
    ...(entry.comment !== undefined ? { comment: entry.comment } : {}),
    locator: {
      body_index: entry.locator.body_index,
      start: entry.locator.start,
      end: entry.locator.end,
    },
  };
}

function validAnnotation(entry: PendingChatAnnotation): boolean {
  return (
    typeof entry.id === "string" &&
    entry.id.length > 0 &&
    entry.id.length <= 128 &&
    (entry.source_role === "assistant"
      ? typeof entry.source_message_id === "string"
      : entry.source_role === "artifact" &&
        typeof entry.source_artifact_id === "string" &&
        entry.source_artifact_id.length > 0 &&
        typeof entry.source_filename === "string" &&
        entry.source_filename.endsWith(".md") &&
        typeof entry.source_updated_at === "string" &&
        Number.isFinite(Date.parse(entry.source_updated_at)) &&
        entry.locator?.body_index === 0) &&
    typeof entry.selected_text === "string" &&
    !!entry.selected_text.trim() &&
    withinLimit(entry.selected_text, MAX_CHAT_ANNOTATION_QUOTE_CODE_POINTS) &&
    (entry.comment == null ||
      (typeof entry.comment === "string" &&
        withinLimit(entry.comment, MAX_ATTACHMENT_COMMENT_CODE_POINTS))) &&
    (entry.commentBuffer === undefined ||
      (typeof entry.commentBuffer === "string" &&
        withinLimit(
          entry.commentBuffer,
          MAX_ATTACHMENT_COMMENT_CODE_POINTS,
        ))) &&
    (entry.submissionId === undefined ||
      typeof entry.submissionId === "string") &&
    !!entry.locator &&
    Number.isInteger(entry.locator.body_index) &&
    entry.locator.body_index >= 0 &&
    Number.isInteger(entry.locator.start) &&
    entry.locator.start >= 0 &&
    Number.isInteger(entry.locator.end) &&
    entry.locator.end > entry.locator.start
  );
}

/** Browser-local domain store. No DOM nodes, focus state, or range geometry enter storage. */
export class ChatDraftStore {
  #loaded = false;
  #localIds: Record<string, string> = {};
  #drafts = new Map<string, ChatDraftSnapshot>();
  #aliases = new Map<string, ChatDraftScope>();
  #runtimeScopes = new Map<string, ChatDraftScope>();
  #historyIds = new Map<string, readonly string[]>();
  #listeners = new Set<() => void>();

  subscribe = (listener: () => void): (() => void) => {
    this.#listeners.add(listener);
    return () => {
      this.#listeners.delete(listener);
    };
  };

  #load() {
    if (this.#loaded || typeof localStorage === "undefined") return;
    this.#loaded = true;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const stored = JSON.parse(raw) as StoredDrafts;
      if (stored.version !== 1 || !stored.localIds || !stored.drafts) return;
      this.#localIds = Object.fromEntries(
        Object.entries(stored.localIds).filter(
          ([, value]) => typeof value === "string",
        ),
      );
      for (const [scopeKey, draft] of Object.entries(stored.drafts)) {
        const scope = JSON.parse(scopeKey) as unknown;
        if (
          !Array.isArray(scope) ||
          scope.length !== 2 ||
          !scope.every((value) => typeof value === "string") ||
          !draft ||
          typeof draft.prompt !== "string" ||
          !Number.isInteger(draft.promptRevision) ||
          !Array.isArray(draft.annotations) ||
          draft.annotations.length > MAX_CHAT_ANNOTATIONS ||
          !draft.annotations.every(validAnnotation) ||
          (draft.creation !== undefined &&
            (typeof draft.creation.creationToken !== "string" ||
              typeof draft.creation.title !== "string" ||
              !draft.creation.workspaceState ||
              !Array.isArray(draft.creation.workspaceState.openDocumentIds) ||
              !draft.creation.workspaceState.pageByDocumentId)) ||
          !Array.isArray(draft.pendingSubmissions) ||
          !draft.pendingSubmissions.every(
            (item) =>
              typeof item.id === "string" &&
              typeof item.text === "string" &&
              Number.isInteger(item.promptRevision) &&
              Array.isArray(item.annotationIds) &&
              Array.isArray(item.selections) &&
              Array.isArray(item.baselineMessageIds),
          )
        )
          continue;
        this.#drafts.set(scopeKey, {
          ...draft,
          annotations: draft.annotations.map((entry) => ({
            ...annotationSnapshot(entry),
            ...(entry.commentBuffer !== undefined
              ? { commentBuffer: entry.commentBuffer }
              : {}),
            ...(entry.submissionId !== undefined
              ? { submissionId: entry.submissionId }
              : {}),
          })),
        });
      }
    } catch {
      // Browser storage can be unavailable or contain data from a interrupted write.
    }
  }

  #persist(notify = true) {
    if (typeof localStorage !== "undefined") {
      try {
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({
            version: 1,
            localIds: this.#localIds,
            drafts: Object.fromEntries(this.#drafts),
          } satisfies StoredDrafts),
        );
      } catch {
        // Keep the active draft usable if the browser denies storage or exhausts quota.
      }
    }
    if (notify) for (const listener of this.#listeners) listener();
  }

  scope(projectId: string, threadId: string | null): ChatDraftScope {
    this.#load();
    if (threadId) return { projectId, draftId: threadId };
    if (!this.#localIds[projectId]) {
      this.#localIds[projectId] = `local:${crypto.randomUUID()}`;
      // Persist identity before text input; reloads use the same unsent scope.
      this.#persist(false);
    }
    return { projectId, draftId: this.#localIds[projectId]! };
  }

  resolveScope(scope: ChatDraftScope): ChatDraftScope {
    return this.#aliases.get(key(scope)) ?? scope;
  }

  getSnapshot(scope: ChatDraftScope): ChatDraftSnapshot {
    this.#load();
    return this.#drafts.get(key(this.resolveScope(scope))) ?? EMPTY_CHAT_DRAFT;
  }

  #publish(scope: ChatDraftScope, draft: ChatDraftSnapshot) {
    this.#drafts.set(key(this.resolveScope(scope)), draft);
    this.#persist();
  }

  bindRuntime(
    projectId: string,
    localThreadId: string,
    canonicalId: string | null,
  ): ChatDraftScope {
    const runtimeKey = JSON.stringify([projectId, localThreadId]);
    let scope = this.#runtimeScopes.get(runtimeKey);
    if (!scope) {
      scope = this.scope(projectId, canonicalId);
      if (
        !canonicalId &&
        [...this.#runtimeScopes.values()].some(
          (other) => key(this.resolveScope(other)) === key(scope!),
        )
      ) {
        // Another unsent runtime (possibly initializing in the background)
        // already owns the reload draft. The newly selected runtime needs its
        // own identity; promotion of the older runtime must not move its text.
        scope = { projectId, draftId: `local:${crypto.randomUUID()}` };
        this.#localIds[projectId] = scope.draftId;
        this.#persist();
      }
      this.#runtimeScopes.set(runtimeKey, scope);
    } else if (
      canonicalId &&
      this.resolveScope(scope).draftId !== canonicalId
    ) {
      this.promote(scope, canonicalId);
    }
    return this.resolveScope(scope);
  }

  promote(scope: ChatDraftScope, threadId: string) {
    const source = this.resolveScope(scope);
    if (source.draftId === threadId) return;
    const target = { projectId: source.projectId, draftId: threadId };
    const { creation: _creation, ...draft } = this.getSnapshot(source);
    this.#drafts.delete(key(source));
    this.#drafts.set(key(target), draft);
    this.#aliases.set(key(source), target);
    this.#historyIds.set(key(target), this.#historyIds.get(key(source)) ?? []);
    if (this.#localIds[source.projectId] === source.draftId)
      delete this.#localIds[source.projectId];
    this.#persist();
  }

  prepareCreation(
    scope: ChatDraftScope,
    input: PendingThreadCreation,
  ): PendingThreadCreation {
    const draft = this.getSnapshot(scope);
    if (draft.creation) return draft.creation;
    const creation = {
      ...input,
      workspaceState: cloneThreadWorkspacePayload(input.workspaceState),
    };
    this.#publish(scope, { ...draft, creation });
    return creation;
  }

  setPrompt(scope: ChatDraftScope, prompt: string) {
    const draft = this.getSnapshot(scope);
    if (prompt === draft.prompt) return;
    this.#publish(scope, {
      ...draft,
      prompt,
      promptRevision: draft.promptRevision + 1,
    });
  }

  addAnnotation(
    scope: ChatDraftScope,
    input: Omit<ChatAnnotation, "id" | "source_role"> &
      (
        | AnnotationSource
        | { source_message_id: string; source_role?: "assistant" }
      ) & { id?: string },
  ): PendingChatAnnotation | null {
    const draft = this.getSnapshot(scope);
    const source: AnnotationSource =
      input.source_role === "artifact"
        ? annotationSource(input)
        : {
            source_role: "assistant",
            source_message_id: input.source_message_id,
          };
    const entry: PendingChatAnnotation = {
      ...annotationSnapshot({
        ...input,
        ...source,
        id: input.id ?? crypto.randomUUID(),
      }),
      commentBuffer: "",
    };
    if (
      draft.annotations.length >= MAX_CHAT_ANNOTATIONS ||
      !validAnnotation(entry) ||
      draft.annotations.some((item) => item.id === entry.id)
    )
      return null;
    this.#publish(scope, {
      ...draft,
      annotations: [...draft.annotations, entry],
    });
    return entry;
  }

  #update(
    scope: ChatDraftScope,
    id: string,
    update: (entry: PendingChatAnnotation) => PendingChatAnnotation,
  ) {
    const draft = this.getSnapshot(scope);
    const entry = draft.annotations.find((item) => item.id === id);
    if (!entry || entry.submissionId) return false;
    this.#publish(scope, {
      ...draft,
      annotations: draft.annotations.map((item) =>
        item.id === id ? update(item) : item,
      ),
    });
    return true;
  }

  beginComment(scope: ChatDraftScope, id: string) {
    return this.#update(scope, id, (entry) => ({
      ...entry,
      commentBuffer: entry.commentBuffer ?? entry.comment ?? "",
    }));
  }

  updateCommentBuffer(scope: ChatDraftScope, id: string, text: string) {
    if (!withinLimit(text, MAX_ATTACHMENT_COMMENT_CODE_POINTS)) return false;
    return this.#update(scope, id, (entry) => ({
      ...entry,
      commentBuffer: text,
      ...(text.length === 0 ? { comment: null } : {}),
    }));
  }

  saveComment(scope: ChatDraftScope, id: string) {
    return this.#update(scope, id, ({ commentBuffer, ...entry }) => ({
      ...entry,
      comment: commentBuffer ?? entry.comment ?? null,
    }));
  }

  dismissEmptyComment(scope: ChatDraftScope, id: string) {
    const entry = this.getSnapshot(scope).annotations.find(
      (item) => item.id === id,
    );
    if (entry?.commentBuffer) return false;
    return this.#update(scope, id, ({ commentBuffer: _buffer, ...item }) => ({
      ...item,
      comment: null,
    }));
  }

  removeAnnotation(scope: ChatDraftScope, id: string) {
    const draft = this.getSnapshot(scope);
    if (
      draft.annotations.some((entry) => entry.id === id && entry.submissionId)
    )
      return false;
    this.#publish(scope, {
      ...draft,
      annotations: draft.annotations.filter((entry) => entry.id !== id),
    });
    return true;
  }

  capture(
    scope: ChatDraftScope,
    submissionId: string,
    text: string,
    selections: CapturedSubmission["selections"],
  ): readonly ChatAnnotation[] {
    const draft = this.getSnapshot(scope);
    if (
      draft.annotations.some(
        (entry) => entry.commentBuffer || entry.submissionId,
      )
    )
      throw new Error("Save the open annotation comment before sending.");
    const captured = draft.annotations.map(annotationSnapshot);
    const submission: CapturedSubmission = {
      id: submissionId,
      text,
      promptRevision: draft.promptRevision + 1,
      annotationIds: captured.map((entry) => entry.id),
      selections,
      baselineMessageIds:
        this.#historyIds.get(key(this.resolveScope(scope))) ?? [],
    };
    this.#publish(scope, {
      ...draft,
      prompt: "",
      promptRevision: submission.promptRevision,
      annotations: captured.map((entry) => ({ ...entry, submissionId })),
      pendingSubmissions: [...draft.pendingSubmissions, submission],
    });
    return captured;
  }

  settle(
    scope: ChatDraftScope,
    submissionId: string,
    outcome: "admitted" | "rejected" | "retired",
  ) {
    const draft = this.getSnapshot(scope);
    const submission = draft.pendingSubmissions.find(
      (item) => item.id === submissionId,
    );
    if (!submission) return false;
    const admitted = outcome === "admitted";
    const restorePrompt =
      !admitted && draft.promptRevision === submission.promptRevision;
    this.#publish(scope, {
      ...draft,
      ...(restorePrompt
        ? { prompt: submission.text, promptRevision: draft.promptRevision + 1 }
        : {}),
      annotations: draft.annotations.flatMap((entry) => {
        if (entry.submissionId !== submissionId) return [entry];
        if (admitted) return [];
        const { submissionId: _id, ...unlocked } = entry;
        return [unlocked];
      }),
      pendingSubmissions: draft.pendingSubmissions.filter(
        (item) => item.id !== submissionId,
      ),
    });
    return restorePrompt;
  }

  observeHistory(scope: ChatDraftScope, messages: readonly PdfChatMessage[]) {
    this.#historyIds.set(
      key(this.resolveScope(scope)),
      messages.map((message) => message.id),
    );
  }

  /** Positive admission is durable even while running; rejection needs current idle history. */
  reconcileHistory(
    scope: ChatDraftScope,
    messages: readonly PdfChatMessage[],
    { rejectUnmatched = false }: { rejectUnmatched?: boolean } = {},
  ) {
    const settlements: {
      submissionId: string;
      outcome: "admitted" | "rejected";
    }[] = [];
    for (const submission of this.getSnapshot(scope).pendingSubmissions) {
      const admitted = messages.some((message) => {
        if (
          message.role !== "user" ||
          submission.baselineMessageIds.includes(message.id)
        )
          return false;
        if (
          message.parts
            .filter((part) => part.type === "text")
            .map((part) => part.text)
            .join("")
            .trim() !== submission.text.trim()
        )
          return false;
        const annotations = message.metadata?.chat_annotations ?? [];
        if (
          annotations.length !== submission.annotationIds.length ||
          !submission.annotationIds.every((id) =>
            annotations.some((entry) => entry.id === id),
          )
        )
          return false;
        const selections = message.metadata?.selections ?? [];
        return (
          selections.length === submission.selections.length &&
          submission.selections.every((entry, index) => {
            const sent = selections[index];
            return (
              sent?.document_id === entry.document_id &&
              sent.text === entry.text &&
              (sent.selected_text ?? sent.text) ===
                (entry.selected_text ?? entry.text) &&
              (sent.comment ?? "") === (entry.comment ?? "")
            );
          })
        );
      });
      if (!admitted && !rejectUnmatched) continue;
      const outcome = admitted ? "admitted" : "rejected";
      this.settle(scope, submission.id, outcome);
      settlements.push({ submissionId: submission.id, outcome });
    }
    this.observeHistory(scope, messages);
    return settlements;
  }

  deleteThread(projectId: string, threadId: string) {
    this.#load();
    const targetKey = key({ projectId, draftId: threadId });
    this.#drafts.delete(targetKey);
    this.#historyIds.delete(targetKey);
    for (const [runtimeKey, scope] of this.#runtimeScopes)
      if (key(this.resolveScope(scope)) === targetKey)
        this.#runtimeScopes.delete(runtimeKey);
    for (const [alias, scope] of this.#aliases)
      if (key(this.resolveScope(scope)) === targetKey)
        this.#aliases.delete(alias);
    this.#persist();
  }

  deleteProject(projectId: string) {
    this.#load();
    delete this.#localIds[projectId];
    for (const scopeKey of this.#drafts.keys())
      if (JSON.parse(scopeKey)[0] === projectId) this.#drafts.delete(scopeKey);
    for (const scopeKey of this.#historyIds.keys())
      if (JSON.parse(scopeKey)[0] === projectId)
        this.#historyIds.delete(scopeKey);
    for (const [runtimeKey, scope] of this.#runtimeScopes)
      if (scope.projectId === projectId) this.#runtimeScopes.delete(runtimeKey);
    for (const [alias, scope] of this.#aliases)
      if (scope.projectId === projectId) this.#aliases.delete(alias);
    this.#persist();
  }
}

export const chatDraftStore = new ChatDraftStore();
