"use client";

/* eslint-disable react-refresh/only-export-components -- the context hook and source components share one feature boundary. */

import {
  createContext,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { MessageSquare } from "lucide-react";
import { toast } from "sonner";

import {
  useChatDraft,
  type PendingChatAnnotation,
} from "@/providers/chat-annotations";
import { useCommentEditor } from "@/sections/chat/attachments/comment-editor";
import { AttachmentReviewBadge } from "@/sections/chat/attachments/attachment-review-badge";
import { transcriptHighlightRects } from "./transcript-highlight";
import {
  captureTranscriptRange,
  restoreTranscriptRange,
  type TranscriptLocator,
} from "./transcript-range";

type Source = { messageId: string; bodyIndex: number; root: HTMLElement };
type Draft = ReturnType<typeof useChatDraft>;
type AnnotationContext = {
  draft: Draft;
  register: (source: Source) => () => void;
  open: (id: string, navigate?: boolean) => void;
  add: (
    messageId: string,
    selection: { selected_text: string; locator: TranscriptLocator },
  ) => void;
  restoreEditor: (source: Source) => void;
};
const Context = createContext<AnnotationContext | null>(null);

export function useHasPendingChatAnnotations() {
  return (use(Context)?.draft.annotations.length ?? 0) > 0;
}
const sourceKey = (messageId: string, bodyIndex: number) =>
  `${messageId}:${bodyIndex}`;
const editorKey = (draft: Draft, id: string) =>
  `chat:${draft.scope.projectId}:${draft.scope.draftId}:${id}`;

function sourceRange(source: Source, entry: PendingChatAnnotation) {
  // A lazy Markdown fallback has a different text model. Wait for the body.
  if (
    !source.root.querySelector(".markdown-content") ||
    source.root.querySelector("[data-annotation-loading]")
  )
    return null;
  return restoreTranscriptRange(
    source.root,
    entry.locator,
    entry.selected_text,
  );
}

function paneBoundary(root: HTMLElement): DOMRect {
  const pane = root.closest<HTMLElement>("[data-chat-transcript-viewport]");
  const rect = pane?.getBoundingClientRect() ?? root.getBoundingClientRect();
  const composerTop =
    pane?.querySelector("[data-chat-composer]")?.getBoundingClientRect().top ??
    rect.bottom;
  return new DOMRect(
    rect.left,
    rect.top,
    rect.width,
    Math.max(40, Math.min(rect.bottom, composerTop) - rect.top),
  );
}

export function ChatAnnotationsProvider({
  projectId,
  threadId,
  children,
}: {
  projectId: string;
  threadId: string | null;
  children: ReactNode;
}) {
  const draft = useChatDraft(projectId, threadId);
  const editor = useCommentEditor();
  const { activeKey, suspend } = editor;
  const sources = useRef(new Map<string, Source>());
  const navigation = useRef(0);
  const pendingNavigation = useRef<{
    id: string;
    request: number;
    editorRevision: number;
    layoutReady: boolean;
  } | null>(null);
  const ownedEditor = useRef<string | null>(null);
  const register = useCallback((source: Source) => {
    const key = sourceKey(source.messageId, source.bodyIndex);
    sources.current.set(key, source);
    return () => {
      if (sources.current.get(key) === source) sources.current.delete(key);
    };
  }, []);

  useEffect(() => {
    const prefix = `chat:${draft.scope.projectId}:${draft.scope.draftId}:`;
    return () => {
      navigation.current += 1;
      if (ownedEditor.current?.startsWith(prefix)) suspend(ownedEditor.current);
    };
  }, [draft.scope.projectId, draft.scope.draftId, suspend]);

  useEffect(() => {
    if (
      activeKey?.startsWith("chat:") &&
      !draft.annotations.some(
        (entry) =>
          editorKey(draft, entry.id) === activeKey && !entry.submissionId,
      )
    )
      suspend(activeKey);
  }, [draft, activeKey, suspend]);

  const openAtSource = (id: string): boolean => {
    const entry = draft.store
      .getSnapshot(draft.scope)
      .annotations.find((item) => item.id === id);
    if (!entry || entry.submissionId) return false;
    const source = sources.current.get(
      sourceKey(entry.source_message_id, entry.locator.body_index),
    );
    if (!source || !sourceRange(source, entry)) return false;
    const key = editorKey(draft, id);
    const opened = editor.open({
      key,
      initialValue: entry.commentBuffer ?? entry.comment ?? "",
      savedValue: entry.comment ?? "",
      onChange: (value) => {
        draft.store.updateCommentBuffer(draft.scope, id, value);
      },
      onSave: () => {
        draft.store.saveComment(draft.scope, id);
      },
      onDismissEmpty: () => {
        draft.store.dismissEmptyComment(draft.scope, id);
      },
      onDelete: () => {
        draft.store.removeAnnotation(draft.scope, id);
      },
      getAnchorRect: () =>
        sourceRange(source, entry)?.getBoundingClientRect() ?? null,
      getBoundaryRect: () => paneBoundary(source.root),
      subscribeToLayout: (listener) => {
        const observer = new ResizeObserver(listener);
        observer.observe(source.root);
        return () => observer.disconnect();
      },
      returnFocus:
        [
          ...(source.root.parentElement?.querySelectorAll<HTMLButtonElement>(
            "[data-chat-annotation-id]",
          ) ?? []),
        ].find((button) => button.dataset.chatAnnotationId === id) ??
        source.root,
    });
    if (opened) {
      ownedEditor.current = key;
      if (entry.commentBuffer === undefined)
        draft.store.beginComment(draft.scope, id);
    }
    return opened;
  };

  const finishNavigation = () => {
    const pending = pendingNavigation.current;
    if (!pending || !pending.layoutReady) return;
    const { id, request, editorRevision } = pending;
    if (
      request !== navigation.current ||
      editorRevision !== editor.getRevision()
    ) {
      pendingNavigation.current = null;
      return;
    }
    const entry = draft.store
      .getSnapshot(draft.scope)
      .annotations.find((item) => item.id === id);
    if (!entry || entry.submissionId) {
      pendingNavigation.current = null;
      return;
    }
    const source = sources.current.get(
      sourceKey(entry.source_message_id, entry.locator.body_index),
    );
    if (!source) return;
    const range = sourceRange(source, entry);
    // The source's scoped layout observer will resume this intent after lazy
    // Markdown/code layout or history hydration. Never search another message.
    if (!range) return;
    pendingNavigation.current = null;
    const viewport = source.root.closest<HTMLElement>(
      "[data-chat-transcript-viewport]",
    );
    const rect = range.getBoundingClientRect();
    const boundary = paneBoundary(source.root);
    viewport?.scrollBy({
      top: rect.top - boundary.top - Math.min(100, boundary.height / 3),
      behavior: "instant",
    });
    requestAnimationFrame(() => {
      if (
        request === navigation.current &&
        editorRevision === editor.getRevision()
      )
        openAtSource(id);
    });
  };

  const open = (id: string, navigate = false) => {
    const request = ++navigation.current;
    pendingNavigation.current = null;
    if (!navigate) {
      openAtSource(id);
      return;
    }
    if (editor.activeKey !== editorKey(draft, id) && !editor.guardSend())
      return;
    const pending = {
      id,
      request,
      editorRevision: editor.getRevision(),
      layoutReady: false,
    };
    pendingNavigation.current = pending;
    void (async () => {
      await document.fonts?.ready;
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      );
      if (pendingNavigation.current !== pending) return;
      pending.layoutReady = true;
      finishNavigation();
    })();
  };

  const add: AnnotationContext["add"] = (source_message_id, selection) => {
    navigation.current += 1;
    if (!editor.guardSend()) return;
    const entry = draft.store.addAnnotation(draft.scope, {
      source_message_id,
      selected_text: selection.selected_text,
      locator: selection.locator,
    });
    if (!entry) {
      toast.error(
        "You can attach up to 32 chat annotations, each at most 50,000 characters.",
      );
      return;
    }
    openAtSource(entry.id);
  };

  const restoreEditor = (source: Source) => {
    if (pendingNavigation.current) {
      finishNavigation();
      return;
    }
    if (editor.activeKey) return;
    const first = draft.store
      .getSnapshot(draft.scope)
      .annotations.find(
        (entry) => entry.commentBuffer !== undefined && !entry.submissionId,
      );
    if (
      first?.source_message_id === source.messageId &&
      first.locator.body_index === source.bodyIndex
    )
      openAtSource(first.id);
  };

  return (
    <Context value={{ draft, register, open, add, restoreEditor }}>
      {children}
    </Context>
  );
}

export function PendingChatAnnotationBadge() {
  const context = use(Context);
  if (!context) return null;
  return (
    <AttachmentReviewBadge
      kind="chat"
      entries={context.draft.annotations.map((entry) => ({
        id: entry.id,
        selectedText: entry.selected_text,
        comment: entry.comment,
        sourceLabel: "Previous assistant response",
        disabled: Boolean(entry.submissionId),
        onEdit: () => context.open(entry.id, true),
        onDelete: () => {
          context.draft.store.removeAnnotation(context.draft.scope, entry.id);
        },
      }))}
    />
  );
}

type SourceProps = {
  messageId: string;
  bodyIndex: number;
  eligible: boolean;
  children: ReactNode;
};

export function ChatAnnotationSource(props: SourceProps) {
  const context = use(Context);
  if (!context) return <>{props.children}</>;
  return <ActiveAnnotationSource {...props} context={context} />;
}

type Decoration = {
  id: string;
  rects: { top: number; left: number; width: number; height: number }[];
  top: number;
  left: number;
};

function ActiveAnnotationSource({
  messageId,
  bodyIndex,
  eligible,
  children,
  context,
}: SourceProps & { context: AnnotationContext }) {
  const rootRef = useRef<HTMLDivElement>(null);
  const contextRef = useRef(context);
  useLayoutEffect(() => {
    contextRef.current = context;
  });
  const [decorations, setDecorations] = useState<Decoration[]>([]);
  const [action, setAction] = useState<{
    selected_text: string;
    locator: TranscriptLocator;
    top: number;
    left: number;
  } | null>(null);
  const actionRef = useRef(action);
  const entriesKey = context.draft.annotations
    .flatMap((entry, index) =>
      entry.source_message_id === messageId &&
      entry.locator.body_index === bodyIndex
        ? [`${entry.id}:${index}:${entry.submissionId ?? ""}`]
        : [],
    )
    .join("|");
  const { register } = context;
  const liveEntries = new Map(
    context.draft.annotations.map((entry, index) => [
      entry.id,
      { number: index + 1, locked: Boolean(entry.submissionId) },
    ]),
  );
  const visibleDecorations = decorations.flatMap((decoration) => {
    const live = liveEntries.get(decoration.id);
    return live ? [{ ...decoration, ...live }] : [];
  });

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    return register({ messageId, bodyIndex, root });
  }, [register, messageId, bodyIndex]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root || (!eligible && !entriesKey)) return;
    let frame = 0;
    let disposed = false;
    const measure = () => {
      if (disposed) return;
      const source = { root, messageId, bodyIndex };
      const bounds = root.getBoundingClientRect();
      const all = contextRef.current.draft.annotations;
      const next: Decoration[] = [];
      for (const entry of all) {
        if (
          entry.source_message_id !== messageId ||
          entry.locator.body_index !== bodyIndex
        )
          continue;
        const range = sourceRange(source, entry);
        if (!range) continue;
        const rects = transcriptHighlightRects(root, range, bounds);
        const last = rects.at(-1);
        if (!last) continue;
        // A reserved gutter keeps markers beside the quotation without
        // covering the following words or adding marker text to the quote.
        const left = Math.max(0, bounds.width - 27);
        let top = last.top;
        while (
          next.some(
            (item) =>
              Math.abs(item.top - top) < 25 && Math.abs(item.left - left) < 28,
          )
        )
          top += 26;
        next.push({
          id: entry.id,
          rects,
          top,
          left,
        });
      }
      setDecorations((previous) =>
        JSON.stringify(previous) === JSON.stringify(next) ? previous : next,
      );
      const pendingAction = actionRef.current;
      if (pendingAction) {
        const range = restoreTranscriptRange(
          root,
          pendingAction.locator,
          pendingAction.selected_text,
        );
        if (range) {
          const rect = range.getBoundingClientRect();
          const boundary = paneBoundary(root);
          const top =
            Math.max(
              boundary.top,
              Math.min(rect.bottom + 5, boundary.bottom - 32),
            ) - bounds.top;
          const left = Math.max(
            0,
            Math.min(bounds.width - 130, rect.left - bounds.left),
          );
          if (top !== pendingAction.top || left !== pendingAction.left) {
            actionRef.current = { ...pendingAction, top, left };
            setAction(actionRef.current);
          }
        } else {
          actionRef.current = null;
          setAction(null);
        }
      }
      contextRef.current.restoreEditor(source);
    };
    const schedule = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    };
    const resize = new ResizeObserver(schedule);
    resize.observe(root);
    const mutation = new MutationObserver(schedule);
    mutation.observe(root, {
      childList: true,
      subtree: true,
      characterData: true,
    });
    window.addEventListener("resize", schedule);
    document.addEventListener("scroll", schedule, true);
    void document.fonts?.ready.then(schedule);
    schedule();
    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      resize.disconnect();
      mutation.disconnect();
      window.removeEventListener("resize", schedule);
      document.removeEventListener("scroll", schedule, true);
    };
  }, [messageId, bodyIndex, entriesKey, eligible]);

  useEffect(() => {
    if (!eligible) {
      actionRef.current = null;
      // eslint-disable-next-line react-hooks/set-state-in-effect -- eligibility changes invalidate the previously captured action.
      setAction(null);
      return;
    }
    const dismiss = (event: PointerEvent) => {
      if ((event.target as Element).closest?.("[data-chat-add-context]"))
        return;
      actionRef.current = null;
      setAction(null);
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [eligible]);

  const capture = () => {
    const root = rootRef.current;
    const selection = window.getSelection();
    if (
      !eligible ||
      !root ||
      !root.querySelector(".markdown-content") ||
      root.querySelector("[data-annotation-loading]") ||
      !selection?.rangeCount
    )
      return;
    const range = selection.getRangeAt(0);
    const captured = captureTranscriptRange(root, range, bodyIndex);
    if (!captured) return;
    const rect = range.getBoundingClientRect();
    const bounds = root.getBoundingClientRect();
    const boundary = paneBoundary(root);
    const next = {
      ...captured,
      top:
        Math.max(
          boundary.top,
          Math.min(rect.bottom + 5, boundary.bottom - 32),
        ) - bounds.top,
      left: Math.max(0, Math.min(bounds.width - 130, rect.left - bounds.left)),
    };
    actionRef.current = next;
    setAction(next);
  };

  return (
    <div className="relative min-w-0 max-w-full">
      <div
        ref={rootRef}
        className={eligible || entriesKey ? "pr-8" : undefined}
        data-chat-annotation-source
        data-chat-message-id={messageId}
        data-chat-body-index={bodyIndex}
        data-chat-annotation-eligible={eligible || undefined}
        tabIndex={-1}
        onPointerUp={capture}
        onKeyUp={(event) => {
          if (event.key === "Shift") capture();
        }}
      >
        {children}
      </div>
      <svg
        data-annotation-exclude
        data-chat-annotation-highlights
        className="pointer-events-none absolute inset-0 h-full w-full overflow-visible text-brand/20"
        aria-hidden="true"
      >
        {/* One fill paints overlapping math/annotation regions only once. */}
        <path
          fill="currentColor"
          d={visibleDecorations
            .flatMap((entry) =>
              entry.rects.map(
                ({ left, top, width, height }) =>
                  `M${left},${top}h${width}v${height}h${-width}Z`,
              ),
            )
            .join(" ")}
        />
      </svg>
      {visibleDecorations.map((entry) => (
        <button
          key={entry.id}
          data-chat-annotation-id={entry.id}
          aria-label={`Edit chat annotation ${entry.number}`}
          disabled={entry.locked}
          type="button"
          onClick={() => context.open(entry.id)}
          className="absolute z-10 flex size-6 select-none items-center justify-center rounded-full border border-brand/30 bg-card text-brand shadow-sm focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-60"
          style={{ top: entry.top, left: entry.left }}
        >
          <span className="relative size-5" aria-hidden="true">
            <MessageSquare className="size-5" strokeWidth={1.5} />
            <span className="absolute inset-x-0 top-px text-center text-[9px] leading-[14px] font-semibold tabular-nums">
              {entry.number}
            </span>
          </span>
        </button>
      ))}
      {eligible && action ? (
        <button
          data-chat-add-context
          type="button"
          className="absolute z-20 rounded-full border border-border bg-popover px-3 py-1.5 text-xs font-medium shadow-md"
          style={{ top: action.top, left: action.left }}
          onPointerDown={(event) => event.preventDefault()}
          onClick={() => {
            const captured = actionRef.current;
            actionRef.current = null;
            setAction(null);
            if (!captured || !eligible) return;
            context.add(messageId, captured);
            window.getSelection()?.removeAllRanges();
          }}
        >
          Add to context
        </button>
      ) : null}
    </div>
  );
}
