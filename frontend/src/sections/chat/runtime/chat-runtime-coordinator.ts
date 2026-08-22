import type { ComposerState } from "@assistant-ui/react";

import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import type {
  ThreadWorkspaceCapture,
  ThreadWorkspacePayload,
} from "@/lib/workspace/thread-state";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import { backendSelectionsForChat } from "@/lib/chat/scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import type { MathReaderRunContext } from "./stream-request";
import type { LlmRouteRefSchema } from "@/lib/api-client/types.gen";
import type { ReasoningEffort } from "@/lib/chat/reasoning-control";
import {
  beginThreadInitialization,
  sameThreadOwner,
  type ThreadOwnership,
  type ThreadRouteOwner,
} from "./thread-ownership";

export type ChatNavigationIntent = Readonly<{
  apiUrl: string;
  generation: number;
  projectId: string;
  threadId: CanonicalThreadId | null;
}>;

export type DraftTransitionOutcome = "ready" | "superseded" | "failed";

export type SubmitToLocalThreadInput = Readonly<{
  localThreadId: string;
  onPreparedSubmission?: (
    submission: Readonly<{
      entries: readonly PendingSelectionEntry[];
      scope: Readonly<{
        apiUrl: string;
        projectId: string;
        threadId: CanonicalThreadId;
      }>;
      submissionId: string;
    }>,
  ) => void;
  readPendingSelections: () => readonly PendingSelectionEntry[];
}>;

export type SubmitToLocalThreadResult =
  | Readonly<{
      type: "submitted";
      threadId: CanonicalThreadId;
    }>
  | Readonly<{ type: "ignored" }>
  | Readonly<{
      type: "blocked";
      reason:
        | "opening"
        | "missing-project"
        | "model-unavailable"
        | "workspace-not-ready";
    }>
  | Readonly<{
      type: "failed";
      error: unknown;
      wasDraft: boolean;
    }>;

export type ChatRuntimeAppendMessage = Readonly<{
  content: readonly [Readonly<{ text: string; type: "text" }>];
  role: "user";
  runConfig: Readonly<{
    custom: Readonly<{ mathReader: MathReaderRunContext }>;
  }>;
}>;

export type ChatRuntimeComposerPort = Readonly<{
  getState: () => Pick<ComposerState, "canSend" | "runConfig" | "text">;
  setText: (text: string) => void;
}>;

export type ChatRuntimeThreadPort = Readonly<{
  append: (message: ChatRuntimeAppendMessage) => void;
  composer: ChatRuntimeComposerPort;
  getState: () => Readonly<{
    isRunning: boolean;
  }>;
}>;

type ChatRuntimeThreadItemState = Readonly<{
  id: string;
  remoteId?: string;
  status: string;
}>;

export type ChatRuntimeCoordinatorRuntimePort = Readonly<{
  getMainItemState: () => ChatRuntimeThreadItemState;
  getSelectedThreadState: () => Readonly<{
    isRunning: boolean;
    messages: readonly unknown[];
  }>;
  getThread: (localThreadId: string) => ChatRuntimeThreadPort;
  getThreadItem: (localThreadId: string) => Readonly<{
    getState: () => ChatRuntimeThreadItemState;
    initialize: () => Promise<void>;
  }>;
  switchToNewThread: () => Promise<void>;
  switchToThread: (threadId: string) => Promise<void>;
}>;

type ChatRuntimeCoordinatorDependencies = Readonly<{
  claimOwnership: (
    localThreadId: string,
    owner: ThreadRouteOwner,
    canonicalId: CanonicalThreadId | null,
  ) => ThreadOwnership;
  createCreationToken: () => string;
  createSubmissionId: () => string;
  commitComposerText: (composer: ChatRuntimeComposerPort, text: string) => void;
  getRuntime: () => ChatRuntimeCoordinatorRuntimePort | null;
  logError: (message: string, error: unknown) => void;
  ownershipForCanonical: (
    canonicalThreadId: CanonicalThreadId,
  ) => ThreadOwnership | null;
  readNavigationIntent: () => ChatNavigationIntent;
  readModelRoute?: (
    localThreadId: string,
  ) => LlmRouteRefSchema | null | undefined;
  readReasoningEffort?: (
    localThreadId: string,
  ) => ReasoningEffort | null | undefined;
  readScope: () => VisibleWorkspaceScope;
  readWorkspaceCapture: () => ThreadWorkspaceCapture | null;
  retainSubmissionDraft: (rollback: SubmissionDraftRollback) => void;
  reportSubmissionSettlement: (settlement: SubmissionSettlement) => void;
  threadOwnerships: Readonly<{
    get: (localThreadId: string) => ThreadOwnership | undefined;
    set: (localThreadId: string, ownership: ThreadOwnership) => unknown;
  }>;
}>;

export type SubmissionSettlement = Readonly<{
  apiUrl: string;
  outcome: "admitted" | "rejected" | "retired";
  projectId: string;
  submissionId: string;
  threadId: CanonicalThreadId;
}>;

export type SubmissionDraftRollback = Readonly<{
  apiUrl: string;
  composer: ChatRuntimeComposerPort;
  projectId: string;
  submissionId: string;
  text: string;
  threadId: CanonicalThreadId;
}>;

function sameNavigationIntent(
  left: ChatNavigationIntent,
  right: ChatNavigationIntent,
) {
  return (
    sameThreadOwner(left, right) &&
    left.generation === right.generation &&
    left.threadId === right.threadId
  );
}

export function createChatRuntimeCoordinator(
  dependencies: ChatRuntimeCoordinatorDependencies,
) {
  const prepareRun = (
    runtime: ChatRuntimeCoordinatorRuntimePort,
    localThreadId: string,
    remoteThreadId: string | undefined,
    title: string,
    scope: VisibleWorkspaceScope,
  ) => {
    const canonicalId = remoteThreadId
      ? canonicalThreadId(remoteThreadId)
      : null;
    const existing =
      dependencies.threadOwnerships.get(localThreadId) ??
      (canonicalId ? dependencies.ownershipForCanonical(canonicalId) : null);
    if (
      existing &&
      (!sameThreadOwner(existing, scope) ||
        (scope.threadId !== null &&
          (existing.lifecycle.state !== "ready" ||
            existing.lifecycle.canonicalThreadId !== scope.threadId)) ||
        (scope.threadId === null && existing.lifecycle.state === "ready"))
    ) {
      return false;
    }
    const mainItemState = runtime.getMainItemState();
    if (mainItemState.id !== localThreadId) return false;
    const ownership =
      existing ??
      dependencies.claimOwnership(localThreadId, scope, canonicalId);
    if (ownership.lifecycle.state === "ready") return true;
    if (mainItemState.status !== "new") return false;
    const navigationIntent = dependencies.readNavigationIntent();
    dependencies.threadOwnerships.set(
      localThreadId,
      beginThreadInitialization(
        ownership,
        dependencies.createCreationToken(),
        {
          generation: navigationIntent.generation,
          visibleThreadId: navigationIntent.threadId,
        },
        title,
      ),
    );
    return true;
  };

  const submitToLocalThread = async ({
    localThreadId,
    onPreparedSubmission,
    readPendingSelections,
  }: SubmitToLocalThreadInput): Promise<SubmitToLocalThreadResult> => {
    const runtime = dependencies.getRuntime();
    if (!runtime) return { type: "blocked", reason: "opening" };

    const actionScope = dependencies.readScope();
    if (!actionScope.projectId) {
      return { type: "blocked", reason: "missing-project" };
    }

    let remoteThreadId: string | undefined;
    try {
      const initialThread = runtime.getThread(localThreadId);
      if (
        dependencies.readModelRoute?.(localThreadId) === undefined &&
        dependencies.readModelRoute
      ) {
        return { type: "blocked", reason: "model-unavailable" };
      }
      const initialComposerState = initialThread.composer.getState();
      const initialPending = readPendingSelections();
      if (
        initialThread.getState().isRunning ||
        !initialComposerState.canSend ||
        initialPending.some((entry) => entry.status === "resolving")
      ) {
        return { type: "ignored" };
      }

      const title = initialComposerState.text.trim();
      if (!title) return { type: "ignored" };

      remoteThreadId = runtime.getThreadItem(localThreadId).getState().remoteId;
      if (
        !prepareRun(runtime, localThreadId, remoteThreadId, title, actionScope)
      ) {
        return { type: "blocked", reason: "opening" };
      }

      let submittingThread = initialThread;
      let submittingComposer = initialThread.composer;
      let composerState = initialComposerState;
      let submittedText = initialComposerState.text.trim();
      let pending = initialPending;
      if (!remoteThreadId) {
        await runtime.getThreadItem(localThreadId).initialize();

        // Initialization can finish after another thread becomes selected. The
        // initiating local ID remains stable, so reacquire that exact thread
        // and every state-sensitive input after the asynchronous boundary.
        submittingThread = runtime.getThread(localThreadId);
        submittingComposer = submittingThread.composer;
        composerState = submittingComposer.getState();
        submittedText = composerState.text.trim();
        pending = readPendingSelections();
        if (
          submittingThread.getState().isRunning ||
          !composerState.canSend ||
          pending.some((entry) => entry.status === "resolving") ||
          !submittedText.trim()
        ) {
          return { type: "ignored" };
        }
      }

      const liveWorkspaceCapture = dependencies.readWorkspaceCapture();
      const ownership = dependencies.threadOwnerships.get(localThreadId);
      const acknowledgedWorkspaceState: ThreadWorkspacePayload | null =
        ownership?.lifecycle.state === "ready"
          ? ownership.lifecycle.workspaceState
          : null;
      const workspaceState =
        liveWorkspaceCapture &&
        sameVisibleWorkspaceScope(liveWorkspaceCapture.scope, actionScope)
          ? liveWorkspaceCapture.payload
          : remoteThreadId
            ? null
            : acknowledgedWorkspaceState;
      if (!workspaceState) {
        return { type: "blocked", reason: "workspace-not-ready" };
      }

      const modelRoute = dependencies.readModelRoute
        ? dependencies.readModelRoute(localThreadId)
        : null;
      if (modelRoute === undefined) {
        return { type: "blocked", reason: "model-unavailable" };
      }
      const reasoningEffort = dependencies.readReasoningEffort
        ? dependencies.readReasoningEffort(localThreadId)
        : null;
      if (reasoningEffort === undefined) {
        return { type: "blocked", reason: "model-unavailable" };
      }

      const submissionId = dependencies.createSubmissionId();
      const context: MathReaderRunContext = {
        localSubmissionId: submissionId,
        modelRoute,
        ...(reasoningEffort ? { reasoningEffort } : {}),
        selections: backendSelectionsForChat(
          pending.map((entry) => entry.selection),
        ),
        workspaceState,
      };
      const submittedRemoteThreadId =
        runtime.getThreadItem(localThreadId).getState().remoteId ??
        remoteThreadId;
      if (!submittedRemoteThreadId) {
        return { type: "blocked", reason: "opening" };
      }
      const submittedThreadId = canonicalThreadId(submittedRemoteThreadId);
      onPreparedSubmission?.({
        entries: pending,
        scope: {
          apiUrl: actionScope.apiUrl,
          projectId: actionScope.projectId,
          threadId: submittedThreadId,
        },
        submissionId,
      });
      dependencies.retainSubmissionDraft({
        apiUrl: actionScope.apiUrl,
        composer: submittingComposer,
        projectId: actionScope.projectId,
        submissionId,
        text: submittedText,
        threadId: submittedThreadId,
      });
      dependencies.commitComposerText(submittingComposer, "");
      try {
        submittingThread.append({
          role: "user",
          content: [{ type: "text", text: submittedText }],
          runConfig: { custom: { mathReader: context } },
        });
      } catch (error) {
        dependencies.reportSubmissionSettlement({
          apiUrl: actionScope.apiUrl,
          outcome: "rejected",
          projectId: actionScope.projectId,
          submissionId,
          threadId: submittedThreadId,
        });
        if (submittingComposer.getState().text === "") {
          dependencies.commitComposerText(submittingComposer, submittedText);
        }
        throw error;
      }
      return {
        type: "submitted",
        threadId: submittedThreadId,
      };
    } catch (error) {
      return { type: "failed", error, wasDraft: !remoteThreadId };
    }
  };

  const transitionToDraft = async (
    intent: ChatNavigationIntent,
  ): Promise<DraftTransitionOutcome> => {
    const runtime = dependencies.getRuntime();
    if (!runtime) return "failed";

    let previous;
    try {
      previous = runtime.getMainItemState();
    } catch (error) {
      dependencies.logError("Failed to select a new chat draft", error);
      return "failed";
    }
    const previousOwnership =
      dependencies.threadOwnerships.get(previous.id) ??
      (previous.remoteId
        ? dependencies.ownershipForCanonical(
            canonicalThreadId(previous.remoteId),
          )
        : null);
    const previousThreadState = runtime.getSelectedThreadState();
    const canRescopeSingleton =
      previous.status === "new" &&
      previousOwnership?.lifecycle.state !== "initializing" &&
      previousThreadState.messages.length === 0 &&
      !previousThreadState.isRunning;

    try {
      await runtime.switchToNewThread();
    } catch (error) {
      dependencies.logError("Failed to select a new chat draft", error);
      return "failed";
    }

    if (!sameNavigationIntent(dependencies.readNavigationIntent(), intent)) {
      const currentScope = dependencies.readScope();
      if (currentScope.threadId) {
        try {
          await runtime.switchToThread(currentScope.threadId);
        } catch (error) {
          dependencies.logError(
            "Failed to restore the current chat thread",
            error,
          );
        }
      }
      return "superseded";
    }

    const selected = runtime.getMainItemState();
    if (selected.id === previous.id && !canRescopeSingleton) {
      dependencies.logError(
        "Failed to select a new chat draft",
        new Error("The chat runtime did not select a new draft."),
      );
      return "failed";
    }
    dependencies.claimOwnership(
      selected.id,
      { apiUrl: intent.apiUrl, projectId: intent.projectId },
      selected.remoteId ? canonicalThreadId(selected.remoteId) : null,
    );
    return "ready";
  };

  return { submitToLocalThread, transitionToDraft } as const;
}
