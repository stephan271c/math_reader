"use client";

import {
  type FormEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { v4 as uuidv4 } from "uuid";
import { parseAsBoolean, useQueryState } from "nuqs";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { pendingSelectionDocumentTitle } from "@/lib/chat/scope";
import {
  sameVisibleWorkspaceScope,
  visibleWorkspaceScopeBelongsToCommand,
} from "@/lib/workspace/visible-scope";
import { ChatComposer } from "@/sections/chat/chat-composer";
import { useStatementCitationTargets } from "@/sections/chat/citations/statement-citation-targets";
import { ChatHeader } from "@/sections/chat/chat-header";
import { showStreamErrorToastOnce } from "@/sections/chat/chat-panel-error-toast";
import {
  MessageList,
  ScrollToBottom,
} from "@/sections/chat/messages/message-list";
import { PendingSelectionCard } from "@/sections/chat/pending-selection-card";
import { useChatActions } from "@/sections/chat/run/use-chat-actions";
import { useChatRunContext } from "@/sections/chat/run/chat-run-context";
import {
  useRegisterChatSurfaceReset,
  useWorkspaceCaptureRef,
} from "@/sections/chat/run/chat-surface-context";
import type { RegenerateResponseTarget } from "@/sections/chat/run/use-thread-live-state";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { SELECTION_PREVIEW_HIGHLIGHT_OWNER } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { useSelection } from "@/providers/selection";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

type DraftCapture = Readonly<{
  clearedRevision: number;
  text: string;
}>;

export function ChatPanel() {
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const routeScopeRef = useLatestRef({
    apiUrl,
    projectId,
    threadId: threadId ?? null,
  });
  const { startNewChatFromHeader } = useWorkspaceNavigation();
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [input, setInput] = useState("");
  const draftRevisionRef = useRef(0);
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);
  const lastError = useRef<string | undefined>(undefined);

  const { clearPendingSelection, pendingSelection } = useSelection();
  const pendingSelectionRef = useLatestRef(pendingSelection);
  const { clearTransientHighlightOwner } = usePdfViewerHighlights();
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  const chatActions = useChatActions({
    apiUrl,
    projectId,
    threadId: threadId ?? null,
  });
  const { edit, fork, regenerate } = chatActions;
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => {
      composerTextareaRef.current?.focus();
    });
  }, []);
  const resetChatSurface = useCallback(() => {
    draftRevisionRef.current += 1;
    setInput("");
    focusComposer();
  }, [focusComposer]);
  useRegisterChatSurfaceReset(resetChatSurface);

  const updateDraft = useCallback((text: string) => {
    draftRevisionRef.current += 1;
    setInput(text);
  }, []);
  const captureAndClearDraft = useCallback((text: string): DraftCapture => {
    draftRevisionRef.current += 1;
    const clearedRevision = draftRevisionRef.current;
    setInput("");
    return { clearedRevision, text };
  }, []);

  const {
    buildCurrentRunContext,
    buildRunContextForSelection,
    settingsPayload,
  } = useChatRunContext({ projectId });
  const citationMessages = chatActions.liveAssistant
    ? [...chatActions.canonicalMessages, chatActions.liveAssistant]
    : chatActions.canonicalMessages;
  const { hydrateStatementCitationTarget, statementCitationTargetsByDocument } =
    useStatementCitationTargets({
      apiUrl,
      messages: citationMessages,
    });

  const pendingSelectionTitle = pendingSelection
    ? pendingSelectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  useEffect(() => {
    const error =
      chatActions.commandError ??
      chatActions.connectionError ??
      (chatActions.generationError
        ? new Error(chatActions.generationError)
        : null);
    showStreamErrorToastOnce(error, lastError);
  }, [
    chatActions.commandError,
    chatActions.connectionError,
    chatActions.generationError,
  ]);

  const chatStarted = Boolean(
    threadId ||
    chatActions.canonicalMessages.length ||
    chatActions.liveAssistant,
  );
  const showLoadingAssistantMessage = Boolean(
    chatActions.isRunning &&
    !chatActions.isBackgroundGeneration &&
    chatActions.liveAssistant &&
    !chatActions.liveAssistant.parts.length,
  );

  const handleSubmit = useCallback(
    (event: FormEvent) => {
      event.preventDefault();
      const submittedText = input.trim();
      if (!submittedText || chatActions.isBusy) return;
      if (!projectId) {
        toast.error(MISSING_PROJECT_MESSAGE);
        return;
      }

      const capturedSelection = pendingSelection;
      const sourceScope = routeScopeRef.current;
      const intentThreadId = sourceScope.threadId ?? uuidv4();
      const humanMessageId = uuidv4();
      const context = buildRunContextForSelection(capturedSelection);
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      if (
        !workspaceCapture ||
        !sameVisibleWorkspaceScope(workspaceCapture.scope, sourceScope)
      ) {
        void chatActions.submit({
          context,
          humanMessageId,
          text: input,
          threadId: intentThreadId,
          workspaceCapture,
        });
        return;
      }
      const draftCapture = captureAndClearDraft(input);

      void (async () => {
        const outcome = await chatActions.submit({
          context,
          humanMessageId,
          text: input,
          threadId: intentThreadId,
          workspaceCapture,
        });
        const currentScope = routeScopeRef.current;
        const ownsCurrentScope = visibleWorkspaceScopeBelongsToCommand(
          currentScope,
          outcome.sourceScope,
          outcome.createdThreadId,
        );

        if (outcome.kind === "definitive-rejection") {
          if (
            ownsCurrentScope &&
            draftRevisionRef.current === draftCapture.clearedRevision
          ) {
            draftRevisionRef.current += 1;
            setInput(draftCapture.text);
          }
          return;
        }
        if (
          !ownsCurrentScope ||
          pendingSelectionRef.current !== capturedSelection
        ) {
          return;
        }
        if (capturedSelection) {
          clearTransientHighlightOwner(
            {
              type: "viewer",
              viewerDocumentId: capturedSelection.identity.viewerDocumentId,
            },
            SELECTION_PREVIEW_HIGHLIGHT_OWNER,
          );
        }
        clearPendingSelection();
      })();
    },
    [
      buildRunContextForSelection,
      captureAndClearDraft,
      captureWorkspaceRef,
      chatActions,
      clearTransientHighlightOwner,
      clearPendingSelection,
      input,
      pendingSelection,
      pendingSelectionRef,
      projectId,
      routeScopeRef,
    ],
  );

  const handleRegenerate = useCallback(
    (target: RegenerateResponseTarget) => {
      void regenerate(target, settingsPayload);
    },
    [regenerate, settingsPayload],
  );

  const handleFork = useCallback(
    (assistantMessageId: string) => {
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      void fork(assistantMessageId, workspaceCapture);
    },
    [captureWorkspaceRef, fork],
  );

  const handleSubmitEdit = useCallback(
    (messageId: string, content: string) => {
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      return edit(
        messageId,
        content,
        buildCurrentRunContext(),
        workspaceCapture,
        {
          selectionMutation: { kind: "preserve" },
        },
      );
    },
    [buildCurrentRunContext, captureWorkspaceRef, edit],
  );

  const handleHideToolCallsChange = useCallback(
    (nextHideToolCalls: boolean) => {
      if (nextHideToolCalls === (hideToolCalls ?? false)) return;
      setHideToolCalls(nextHideToolCalls);
    },
    [hideToolCalls, setHideToolCalls],
  );

  const handleShowReasoningChange = useCallback(
    (nextShowReasoning: boolean) => {
      if (nextShowReasoning === (showReasoning ?? false)) return;
      setShowReasoning(nextShowReasoning);
    },
    [setShowReasoning, showReasoning],
  );

  return (
    <div className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-transparent">
      <ChatHeader onNewThread={startNewChatFromHeader} />

      <MessageList
        actions={{
          onFork: handleFork,
          onRegenerate: handleRegenerate,
          onSubmitEdit: handleSubmitEdit,
        }}
        assistantRendering={{
          hideToolCalls: hideToolCalls ?? false,
          hydrateCitationTarget: hydrateStatementCitationTarget,
          showReasoning: showReasoning ?? false,
          statementCitationTargetsByDocument,
        }}
        canonicalMessages={chatActions.canonicalMessages}
        chatStarted={chatStarted}
        footer={
          <div className="sticky bottom-0 flex w-full min-w-0 flex-col items-center gap-4 bg-white/96 pb-4 pt-3 backdrop-blur">
            {!chatStarted ? (
              <div className="flex w-full min-w-0 max-w-full items-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                Ask questions about the open PDFs. Active viewer tabs define the
                document scope for this thread.
              </div>
            ) : null}

            {pendingSelection && pendingSelectionTitle ? (
              <PendingSelectionCard
                pendingSelection={pendingSelection}
                title={pendingSelectionTitle}
                onClear={() => {
                  clearTransientHighlightOwner(
                    {
                      type: "viewer",
                      viewerDocumentId:
                        pendingSelection.identity.viewerDocumentId,
                    },
                    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
                  );
                  clearPendingSelection();
                }}
              />
            ) : null}

            <ScrollToBottom className="absolute bottom-full mb-4 animate-in fade-in-0 zoom-in-95" />

            <ChatComposer
              canStop={chatActions.canStop}
              hideToolCalls={hideToolCalls ?? false}
              input={input}
              isBusy={chatActions.isBusy}
              isStopPending={chatActions.isStopPending}
              showReasoning={showReasoning ?? false}
              textareaRef={composerTextareaRef}
              onCancel={() => void chatActions.stop()}
              onHideToolCallsChange={handleHideToolCallsChange}
              onInputChange={updateDraft}
              onShowReasoningChange={handleShowReasoningChange}
              onSubmit={handleSubmit}
            />
          </div>
        }
        presentation={{
          generationError: chatActions.generationError,
          isBusy: chatActions.isBusy,
          isRunning: chatActions.isRunning,
          liveAssistant: chatActions.liveAssistant,
          regeneration: chatActions.regeneration,
          showBackgroundGeneration: chatActions.isBackgroundGeneration,
          showLoadingAssistantMessage,
        }}
        projectDocuments={projectDocuments}
      />
    </div>
  );
}
