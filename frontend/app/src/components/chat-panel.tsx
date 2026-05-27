"use client";

import Image from "next/image";
import { v4 as uuidv4 } from "uuid";
import {
  FormEvent,
  ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ArrowDown, LoaderCircle, SquarePen } from "lucide-react";
import { parseAsBoolean, useQueryState } from "nuqs";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  AssistantMessage,
  AssistantMessageLoading,
} from "@/components/thread/messages/ai";
import { HumanMessage } from "@/components/thread/messages/human";
import {
  buildHumanMessage,
  buildRunContext,
  buildSubmitPayload,
  formatSelectionPages,
  selectionDocumentTitle,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { cn } from "@/lib/utils";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject, useSelection } from "@/providers/Project";
import { useStreamContext, type StateType } from "@/providers/Stream";
import { useSettingsStore } from "@/lib/settings-store";
import { hasAssistantTextOutput } from "@/lib/chat-stream-state";
import {
  getDocumentStatementDetail,
  listDocumentStatementCatalog,
} from "@/lib/backend-api";
import {
  citationTargetFromStatementDetail,
  citationDocumentIdsFromKey,
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
  citationTargetsFromStatementCatalog,
  nextCitationDocumentIdsToLoad,
  type CitationTarget,
} from "@/lib/chat-citations";
import { MarkdownText } from "@/components/thread/markdown-text";

const STREAM_STALL_MS = 500;

function StickyToBottomContent(props: {
  content: ReactNode;
  footer?: ReactNode;
  className?: string;
  contentClassName?: string;
}) {
  const context = useStickToBottomContext();

  return (
    <div
      ref={context.scrollRef}
      style={{ width: "100%", height: "100%" }}
      className={props.className}
    >
      <div ref={context.contentRef} className={props.contentClassName}>
        {props.content}
      </div>
      {props.footer}
    </div>
  );
}

function ScrollToBottom(props: { className?: string }) {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext();
  if (isAtBottom) return null;

  return (
    <Button
      variant="outline"
      className={props.className}
      onClick={() => scrollToBottom()}
    >
      <ArrowDown className="h-4 w-4" />
      <span>Scroll to bottom</span>
    </Button>
  );
}

export function ChatPanel() {
  const [threadId, setThreadId] = useQueryState("threadId");
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [input, setInput] = useState("");
  const [assistantTextReceived, setAssistantTextReceived] = useState(false);
  const [
    statementCitationTargetsByDocument,
    setStatementCitationTargetsByDocument,
  ] = useState<Record<string, CitationTarget[]>>({});
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);
  const { apiUrl, projectId, projectDocuments } = useProject();
  const { pendingSelection, setPendingSelection } = useSelection();
  const {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
  } = useSettingsStore();
  const {
    viewerState,
    currentPageByDocument,
    clearDocumentHighlights,
    resolveDocumentId,
  } = usePdfViewer();

  const stream = useStreamContext();
  const messages = stream.messages;
  const isLoading = stream.isLoading;

  const lastError = useRef<string | undefined>(undefined);
  const statementCitationLoadedDocumentIds = useRef<Set<string>>(new Set());
  const statementCitationInFlightDocumentIds = useRef<Set<string>>(new Set());
  const statementDetailTargets = useRef<Map<string, CitationTarget>>(new Map());
  const statementDetailRequests = useRef<Map<string, Promise<CitationTarget>>>(
    new Map(),
  );
  const statementCitationApiGeneration = useRef(0);
  const currentPdfName = viewerState.activeDocumentId
    ? (viewerState.documents[viewerState.activeDocumentId]?.name ?? null)
    : null;
  const activeViewerDocument = viewerState.activeDocumentId
    ? viewerState.documents[viewerState.activeDocumentId]
    : null;
  const currentPdfDocumentId =
    viewerState.activeDocumentId &&
    activeViewerDocument?.uploadStatus !== "uploading" &&
    activeViewerDocument?.uploadStatus !== "error"
      ? resolveDocumentId(viewerState.activeDocumentId)
      : null;
  const currentPdfPageNumber = viewerState.activeDocumentId
    ? (currentPageByDocument[viewerState.activeDocumentId] ?? null)
    : null;
  const currentPdfPage =
    currentPdfDocumentId && currentPdfPageNumber
      ? {
          document_id: currentPdfDocumentId,
          page_index: currentPdfPageNumber - 1,
          page_number: currentPdfPageNumber,
        }
      : null;
  const pendingSelectionTitle = pendingSelection
    ? selectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  const statementCitationDocumentIdKey = useMemo(
    () => citationDocumentIdsKey(citationDocumentIdsFromMessages(messages)),
    [messages],
  );

  useEffect(() => {
    statementCitationLoadedDocumentIds.current.clear();
    statementCitationInFlightDocumentIds.current.clear();
    statementDetailTargets.current.clear();
    statementDetailRequests.current.clear();
    statementCitationApiGeneration.current += 1;
    setStatementCitationTargetsByDocument({});
  }, [apiUrl]);

  useEffect(() => {
    const documentIds = citationDocumentIdsFromKey(
      statementCitationDocumentIdKey,
    );
    if (!documentIds.length) {
      statementCitationLoadedDocumentIds.current.clear();
      statementCitationInFlightDocumentIds.current.clear();
      setStatementCitationTargetsByDocument({});
      return;
    }

    const pendingDocumentIds = nextCitationDocumentIdsToLoad(
      documentIds,
      statementCitationLoadedDocumentIds.current,
      statementCitationInFlightDocumentIds.current,
    );
    if (!pendingDocumentIds.length) return;

    const generation = statementCitationApiGeneration.current;
    pendingDocumentIds.forEach((documentId) => {
      statementCitationInFlightDocumentIds.current.add(documentId);
    });

    let cancelled = false;
    Promise.all(
      pendingDocumentIds.map(async (documentId) => {
        try {
          const items = await listDocumentStatementCatalog(apiUrl, documentId);
          return [
            documentId,
            citationTargetsFromStatementCatalog(items),
          ] as const;
        } catch (error) {
          console.error(error);
          return [documentId, []] as const;
        }
      }),
    )
      .then((entries) => {
        if (
          cancelled ||
          generation !== statementCitationApiGeneration.current
        ) {
          return;
        }
        setStatementCitationTargetsByDocument((current) => ({
          ...current,
          ...Object.fromEntries(entries),
        }));
        entries.forEach(([documentId]) => {
          statementCitationLoadedDocumentIds.current.add(documentId);
        });
      })
      .finally(() => {
        if (generation !== statementCitationApiGeneration.current) return;
        pendingDocumentIds.forEach((documentId) => {
          statementCitationInFlightDocumentIds.current.delete(documentId);
        });
      });

    return () => {
      cancelled = true;
    };
  }, [apiUrl, statementCitationDocumentIdKey]);

  const hydrateStatementCitationTarget = useCallback(
    async (target: CitationTarget): Promise<CitationTarget> => {
      if (
        target.kind !== "statement" ||
        target.statementIndex === undefined ||
        target.regions.length > 0 ||
        target.pageIndices.length > 0
      ) {
        return target;
      }

      const cacheKey = `${target.documentId}:${target.statementIndex}`;
      const cachedTarget = statementDetailTargets.current.get(cacheKey);
      if (cachedTarget) return cachedTarget;

      const generation = statementCitationApiGeneration.current;
      let request = statementDetailRequests.current.get(cacheKey);
      if (!request) {
        const detailRequest = getDocumentStatementDetail(
          apiUrl,
          target.documentId,
          target.statementIndex,
        )
          .then((detail) => {
            const hydratedTarget = citationTargetFromStatementDetail(detail);
            if (generation === statementCitationApiGeneration.current) {
              statementDetailTargets.current.set(cacheKey, hydratedTarget);
              setStatementCitationTargetsByDocument((current) => {
                const documentTargets = current[target.documentId] ?? [];
                if (!documentTargets.some((item) => item.id === target.id)) {
                  return current;
                }
                return {
                  ...current,
                  [target.documentId]: documentTargets.map((item) =>
                    item.id === target.id ? hydratedTarget : item,
                  ),
                };
              });
            }
            return hydratedTarget;
          })
          .finally(() => {
            if (statementDetailRequests.current.get(cacheKey) === detailRequest) {
              statementDetailRequests.current.delete(cacheKey);
            }
          });
        request = detailRequest;
        statementDetailRequests.current.set(cacheKey, request);
      }

      return await request;
    },
    [apiUrl],
  );

  useEffect(() => {
    if (!stream.error) {
      lastError.current = undefined;
      return;
    }

    try {
      const message = (stream.error as { message?: string }).message;
      if (!message || lastError.current === message) {
        return;
      }

      lastError.current = message;
      toast.error("An error occurred. Please try again.", {
        description: (
          <p>
            <strong>Error:</strong> <code>{message}</code>
          </p>
        ),
        richColors: true,
        closeButton: true,
      });
    } catch {
      // no-op
    }
  }, [stream.error]);

  const activeRunHumanMessageId = useRef<string | null>(null);
  useEffect(() => {
    setShowStalledStreamIndicator(false);

    if (!isLoading) {
      return;
    }

    const timeout = window.setTimeout(() => {
      setShowStalledStreamIndicator(true);
    }, STREAM_STALL_MS);

    return () => window.clearTimeout(timeout);
  }, [isLoading, messages]);

  useEffect(() => {
    if (!isLoading || !activeRunHumanMessageId.current) {
      return;
    }

    const humanIndex = messages.findIndex(
      (message) => message.id === activeRunHumanMessageId.current,
    );
    if (humanIndex < 0) return;

    if (hasAssistantTextOutput(messages.slice(humanIndex + 1))) {
      setAssistantTextReceived(true);
    }
  }, [isLoading, messages]);

  useEffect(() => {
    if (!isLoading) {
      activeRunHumanMessageId.current = null;
    }
  }, [isLoading]);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!input.trim() || isLoading) return;

    setAssistantTextReceived(false);

    const newHumanMessage = buildHumanMessage(
      uuidv4(),
      input,
      pendingSelection,
    );
    activeRunHumanMessageId.current = newHumanMessage.id ?? null;

    const context = buildRunContext(
      projectId,
      pendingSelection,
      currentPdfName,
      currentPdfDocumentId,
      {
        agentApiKey,
        agentModel,
        agentProvider,
        agentBaseUrl,
        agentReasoningEffort,
      },
      currentPdfPage,
    );

    stream.submit(buildSubmitPayload([newHumanMessage]), {
      context,
      optimisticValues: (prev: StateType) => ({
        messages: [...(prev.messages ?? []), newHumanMessage],
      }),
    });

    setInput("");
    if (pendingSelection) {
      clearDocumentHighlights(pendingSelection.document_id);
    }
    setPendingSelection(null);
  };

  const buildCurrentRunContext = () =>
    buildRunContext(
      projectId,
      null,
      currentPdfName,
      currentPdfDocumentId,
      {
        agentApiKey,
        agentModel,
        agentProvider,
        agentBaseUrl,
        agentReasoningEffort,
      },
      currentPdfPage,
    );

  const handleRegenerate = () => {
    const latestAssistant = [...messages]
      .reverse()
      .find(
        (message): message is Message & { role: "assistant"; id: string } =>
          message.role === "assistant" && !!message.id,
      );
    if (!latestAssistant || isLoading) return;
    setAssistantTextReceived(false);
    stream.rerun(latestAssistant.id, buildCurrentRunContext());
  };

  const handleSubmitEdit = (messageId: string, content: string) => {
    if (isLoading) return;
    activeRunHumanMessageId.current = messageId;
    setAssistantTextReceived(false);
    stream.edit(messageId, content, buildCurrentRunContext());
  };

  const chatStarted = !!threadId || !!messages.length;
  const hasNoAIOrToolMessages = !messages.find(
    (message: Message) => message.role === "assistant",
  );
  const latestAssistantMessageId = [...messages]
    .reverse()
    .find((message) => message.role === "assistant" && !!message.id)?.id;
  const latestHumanMessageId = [...messages]
    .reverse()
    .find((message) => message.role === "user" && !!message.id)?.id;

  return (
    <div className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-transparent">
      <div className="border-b border-slate-200 bg-white/40 px-4 py-3 backdrop-blur">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="rounded-xl border border-slate-200 bg-white/80 p-1">
              <Image
                src="/new_favicon.png"
                alt=""
                width={32}
                height={32}
                aria-hidden="true"
                className="rounded-lg"
                priority
              />
            </div>
            <div className="min-w-0">
              <h2 className="truncate text-sm font-semibold uppercase tracking-[0.24em] text-slate-500">
                Research Chat
              </h2>
              <p className="truncate text-base font-semibold text-slate-900">
                Agent Chat
              </p>
            </div>
          </div>

          <Button variant="ghost" size="icon" onClick={() => setThreadId(null)}>
            <SquarePen className="size-4" />
          </Button>
        </div>
      </div>

      <StickToBottom className="relative min-w-0 flex-1 overflow-hidden">
        <StickyToBottomContent
          className={cn(
            "absolute inset-0 min-w-0 overflow-x-hidden overflow-y-auto px-4 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-slate-300 [&::-webkit-scrollbar]:w-1.5",
            !chatStarted && "flex flex-col items-stretch pt-24",
          )}
          contentClassName="mx-auto flex w-full min-w-0 max-w-3xl flex-col gap-4 pt-6 pb-20"
          content={
            <>
              {messages.map((message: Message, index: number) =>
                message.role === "user" ? (
                  <HumanMessage
                    key={message.id || `${message.role}-${index}`}
                    message={message}
                    isLoading={isLoading}
                    canEdit={message.id === latestHumanMessageId}
                    projectDocuments={projectDocuments}
                    onSubmitEdit={(content) => {
                      if (message.id) handleSubmitEdit(message.id, content);
                    }}
                  />
                ) : (
                  <AssistantMessage
                    key={message.id || `${message.role}-${index}`}
                    message={message}
                    isLoading={isLoading}
                    canRegenerate={message.id === latestAssistantMessageId}
                    handleRegenerate={handleRegenerate}
                    hideToolCalls={hideToolCalls ?? false}
                    showReasoning={showReasoning ?? false}
                    statementCitationTargetsByDocument={
                      statementCitationTargetsByDocument
                    }
                    hydrateCitationTarget={hydrateStatementCitationTarget}
                  />
                ),
              )}
              {hasNoAIOrToolMessages && !!stream.interrupt && null}
              {isLoading &&
                (!assistantTextReceived || showStalledStreamIndicator) && (
                  <AssistantMessageLoading />
                )}
            </>
          }
          footer={
            <div className="sticky bottom-0 flex w-full min-w-0 flex-col items-center gap-4 bg-white/96 pb-4 pt-3 backdrop-blur">
              {!chatStarted && (
                <div className="flex w-full min-w-0 max-w-full items-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                  Ask questions about the open PDFs. Active viewer tabs define
                  the document scope for this thread.
                </div>
              )}

              {pendingSelection && (
                <div className="w-full min-w-0 max-w-full rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-4 py-3 text-sm text-slate-700 shadow-sm">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#2F6868]">
                        Pending selection
                      </p>
                      <div className="mt-1 line-clamp-3 min-w-0 text-sm leading-6 text-slate-700">
                        <MarkdownText
                          suppressLinksAndImages
                          className="text-sm leading-6 [&_blockquote]:my-1 [&_blockquote]:pl-3 [&_h1]:my-1 [&_h1]:text-base [&_h2]:my-1 [&_h2]:text-base [&_h3]:my-1 [&_h3]:text-base [&_h4]:my-1 [&_h4]:text-sm [&_li]:mt-0 [&_ol]:my-1 [&_ol]:ml-4 [&_p]:my-0 [&_p]:leading-6 [&_pre]:my-1 [&_table]:my-1 [&_ul]:my-1 [&_ul]:ml-4"
                        >
                          {pendingSelection.text}
                        </MarkdownText>
                      </div>
                      <p className="mt-2 break-words text-xs text-slate-500">
                        {pendingSelectionTitle},{" "}
                        {formatSelectionPages(pendingSelection.pages)}. This
                        selection will be sent with your next message.
                      </p>
                    </div>

                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="shrink-0 text-slate-500 hover:text-slate-900"
                      onClick={() => {
                        clearDocumentHighlights(pendingSelection.document_id);
                        setPendingSelection(null);
                      }}
                    >
                      Clear
                    </Button>
                  </div>
                </div>
              )}

              <ScrollToBottom className="absolute bottom-full mb-4 animate-in fade-in-0 zoom-in-95" />

              <div className="w-full min-w-0 max-w-full rounded-3xl border border-slate-200 bg-slate-50 shadow-sm">
                <form
                  onSubmit={handleSubmit}
                  className="grid min-w-0 grid-rows-[1fr_auto] gap-2"
                >
                  <textarea
                    value={input}
                    onChange={(event) => setInput(event.target.value)}
                    onKeyDown={(event) => {
                      if (
                        event.key === "Enter" &&
                        !event.shiftKey &&
                        !event.metaKey &&
                        !event.nativeEvent.isComposing
                      ) {
                        event.preventDefault();
                        const element = event.target as HTMLElement | undefined;
                        element?.closest("form")?.requestSubmit();
                      }
                    }}
                    placeholder="Ask about the open PDFs..."
                    className="field-sizing-content w-full min-w-0 max-w-full resize-none border-none bg-transparent px-4 pt-4 pb-0 shadow-none outline-none"
                  />

                  <div className="flex flex-wrap items-center justify-between gap-3 px-3 pt-2 pb-3">
                    <div className="flex min-w-0 items-center space-x-2">
                      <Switch
                        id="render-tool-calls"
                        checked={hideToolCalls ?? false}
                        onCheckedChange={setHideToolCalls}
                      />
                      <Label
                        htmlFor="render-tool-calls"
                        className="text-sm text-slate-600"
                      >
                        Hide Steps
                      </Label>
                    </div>
                    <div className="flex min-w-0 items-center space-x-2">
                      <Switch
                        id="render-reasoning"
                        checked={showReasoning ?? false}
                        onCheckedChange={setShowReasoning}
                      />
                      <Label
                        htmlFor="render-reasoning"
                        className="text-sm text-slate-600"
                      >
                        Show Reasoning
                      </Label>
                    </div>

                    {stream.isLoading ? (
                      <Button onClick={() => stream.stop()}>
                        <LoaderCircle className="h-4 w-4 animate-spin" />
                        Cancel
                      </Button>
                    ) : (
                      <Button
                        type="submit"
                        disabled={isLoading || !input.trim()}
                      >
                        Send
                      </Button>
                    )}
                  </div>
                </form>
              </div>
            </div>
          }
        />
      </StickToBottom>
    </div>
  );
}
