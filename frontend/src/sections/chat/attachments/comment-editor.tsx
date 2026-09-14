"use client";

/* eslint-disable react-refresh/only-export-components -- editor state and its provider form one public interface. */

import { Check, Trash2 } from "lucide-react";
import {
  createContext,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";

export const MAX_ATTACHMENT_COMMENT_CODE_POINTS = 20_000;

export interface CommentEditorConfig {
  key: string;
  initialValue: string;
  savedValue: string;
  onChange: (value: string) => void;
  onSave: (value: string) => void;
  onDismissEmpty: () => void;
  onDelete: () => void;
  getAnchorRect: () => DOMRect | null;
  getBoundaryRect?: () => DOMRect | null;
  subscribeToLayout?: (listener: () => void) => () => void;
  returnFocus?: HTMLElement | null;
}

interface OpenCommentEditor {
  config: CommentEditorConfig;
  value: string;
}

interface CommentEditorController {
  activeKey: string | null;
  open: (config: CommentEditorConfig) => boolean;
  /** Navigation hides the UI while the owning draft keeps its unchecked buffer. */
  suspend: (key: string) => void;
  guardSend: () => boolean;
  getRevision: () => number;
}

const CommentEditorContext = createContext<CommentEditorController | null>(
  null,
);

export function useCommentEditor(): CommentEditorController {
  const context = use(CommentEditorContext);
  if (!context)
    throw new Error("Comment editor requires CommentEditorProvider");
  return context;
}

function subscribeToFullscreenChange(listener: () => void) {
  document.addEventListener("fullscreenchange", listener);
  return () => document.removeEventListener("fullscreenchange", listener);
}

export function CommentEditorProvider({ children }: { children?: ReactNode }) {
  // This provider sits above the workspace's overlay context. Body portals
  // are hidden behind native fullscreen, so follow its active element directly.
  const fullscreenElement = useSyncExternalStore(
    subscribeToFullscreenChange,
    () => document.fullscreenElement,
    () => null,
  );
  const [editor, setEditor] = useState<OpenCommentEditor | null>(null);
  const editorRef = useRef<OpenCommentEditor | null>(null);
  const revisionRef = useRef(0);
  const fieldRef = useRef<HTMLTextAreaElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [saveCue, setSaveCue] = useState(0);
  const [position, setPosition] = useState<{
    left: number;
    top: number;
    width: number;
  } | null>(null);

  const publish = useCallback((next: OpenCommentEditor | null) => {
    editorRef.current = next;
    setEditor(next);
  }, []);

  const cueSave = useCallback(() => {
    setSaveCue((count) => count + 1);
    const box = boxRef.current;
    if (
      box &&
      !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
    ) {
      box.animate?.(
        [
          { transform: "translateX(0)" },
          { transform: "translateX(-5px)" },
          { transform: "translateX(5px)" },
          { transform: "translateX(-3px)" },
          { transform: "translateX(0)" },
        ],
        { duration: 240 },
      );
    }
  }, []);

  const close = useCallback(
    (restoreFocus = true) => {
      const previous = editorRef.current;
      revisionRef.current += 1;
      publish(null);
      if (restoreFocus && previous?.config.returnFocus?.isConnected) {
        previous.config.returnFocus.focus({ preventScroll: true });
      }
    },
    [publish],
  );

  const guardSend = useCallback(
    (focusEditor = true) => {
      const current = editorRef.current;
      if (!current) return true;
      if (
        current.value.length > 0 &&
        current.value !== current.config.savedValue
      ) {
        cueSave();
        if (focusEditor) fieldRef.current?.focus({ preventScroll: true });
        return false;
      }
      // End the persisted editing session even when its buffer is unchanged.
      if (current.value.length === 0) current.config.onDismissEmpty();
      else current.config.onSave(current.value);
      close(false);
      return true;
    },
    [close, cueSave],
  );

  const open = useCallback(
    (config: CommentEditorConfig) => {
      const current = editorRef.current;
      if (current?.config.key === config.key) {
        fieldRef.current?.focus({ preventScroll: true });
        return true;
      }
      if (!guardSend()) return false;
      setSaveCue(0);
      setPosition(null);
      revisionRef.current += 1;
      publish({ config, value: config.initialValue });
      return true;
    },
    [guardSend, publish],
  );

  const suspend = useCallback(
    (key: string) => {
      if (editorRef.current?.config.key === key) close(false);
    },
    [close],
  );
  const getRevision = useCallback(() => revisionRef.current, []);
  const activeKey = editor?.config.key ?? null;
  const hasPosition = position !== null;

  useEffect(() => {
    if (!activeKey) return;
    const outside = (event: PointerEvent) => {
      if (
        event.target instanceof Node &&
        boxRef.current?.contains(event.target)
      )
        return;
      // Keep the pointer target alive through its click. Moving focus into the
      // editor here can dismiss a review popover before its pencil runs.
      guardSend(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.isComposing) return;
      event.preventDefault();
      event.stopPropagation();
      const current = editorRef.current;
      if (guardSend() && current?.config.returnFocus?.isConnected)
        current.config.returnFocus.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape, true);
    return () => {
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("keydown", escape, true);
    };
  }, [activeKey, guardSend]);

  useLayoutEffect(() => {
    const currentEditor = editorRef.current;
    if (!currentEditor) return;
    const field = fieldRef.current;
    if (field) {
      field.style.height = "24px";
      field.style.height = `${Math.min(144, Math.max(24, field.scrollHeight))}px`;
    }
    const update = () => {
      const current = editorRef.current;
      const anchor = current?.config.getAnchorRect();
      if (!current || !anchor) {
        setPosition(null);
        return;
      }
      const boundary = current.config.getBoundaryRect?.();
      const leftEdge = Math.max(8, boundary?.left ?? 8);
      const rightEdge = Math.min(
        window.innerWidth - 8,
        boundary?.right ?? window.innerWidth - 8,
      );
      const topEdge = Math.max(8, boundary?.top ?? 8);
      const bottomEdge = Math.min(
        window.innerHeight - 8,
        boundary?.bottom ?? window.innerHeight - 8,
      );
      const width = Math.min(336, Math.max(160, rightEdge - leftEdge - 8));
      const height = boxRef.current?.offsetHeight ?? 48;
      const below = anchor.bottom + 8;
      setPosition({
        left: Math.max(leftEdge, Math.min(anchor.left, rightEdge - width)),
        top: Math.max(
          topEdge,
          Math.min(
            below + height <= bottomEdge ? below : anchor.top - height - 8,
            bottomEdge - height,
          ),
        ),
        width,
      });
    };
    update();
    const frame = requestAnimationFrame(update);
    const unsubscribe = currentEditor.config.subscribeToLayout?.(update);
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    const observer = new ResizeObserver(update);
    if (boxRef.current) observer.observe(boxRef.current);
    return () => {
      cancelAnimationFrame(frame);
      unsubscribe?.();
      observer.disconnect();
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
    };
  }, [activeKey, editor?.value, fullscreenElement]);

  useEffect(() => {
    if (activeKey && hasPosition)
      fieldRef.current?.focus({ preventScroll: true });
  }, [activeKey, hasPosition, fullscreenElement]);

  const controller = useMemo(
    () => ({
      activeKey: editor?.config.key ?? null,
      open,
      suspend,
      guardSend,
      getRevision,
    }),
    [editor?.config.key, open, suspend, guardSend, getRevision],
  );
  return (
    <CommentEditorContext.Provider value={controller}>
      {children}
      {editor && typeof document !== "undefined"
        ? createPortal(
            <div
              ref={boxRef}
              role="dialog"
              aria-label="Optional attachment comment"
              data-attachment-comment-editor=""
              className={`fixed z-[80] flex items-start gap-1 rounded-[24px] border bg-card p-2 text-foreground shadow-lg ${saveCue ? "border-brand ring-2 ring-brand/35" : "border-border"}`}
              style={{
                left: position?.left,
                top: position?.top,
                width: position?.width ?? 336,
                visibility: position ? "visible" : "hidden",
              }}
            >
              <textarea
                ref={fieldRef}
                rows={1}
                aria-label="Add optional comment"
                placeholder="Add optional comment"
                value={editor.value}
                className="min-w-0 flex-1 resize-none overflow-y-auto whitespace-pre-wrap break-words bg-transparent px-2 text-sm leading-6 text-foreground outline-none placeholder:text-muted-foreground [overflow-wrap:anywhere]"
                style={{ maxHeight: 144 }}
                onChange={(event) => {
                  const current = editorRef.current;
                  if (!current) return;
                  const value = event.target.value;
                  if (
                    Array.from(value).length >
                    MAX_ATTACHMENT_COMMENT_CODE_POINTS
                  ) {
                    cueSave();
                    return;
                  }
                  current.config.onChange(value);
                  setSaveCue(0);
                  publish({ ...current, value });
                }}
              />
              <button
                type="button"
                aria-label="Delete attachment"
                className="rounded-full p-1.5 text-muted-foreground hover:bg-muted hover:text-destructive focus-visible:ring-2 focus-visible:ring-ring"
                onClick={() => {
                  editorRef.current?.config.onDelete();
                  close(false);
                  requestAnimationFrame(() =>
                    document
                      .querySelector<HTMLTextAreaElement>(
                        "[data-chat-composer] textarea",
                      )
                      ?.focus({ preventScroll: true }),
                  );
                }}
              >
                <Trash2 className="size-4" />
              </button>
              {editor.value.length > 0 ? (
                <button
                  type="button"
                  aria-label="Save comment"
                  className="rounded-full bg-brand p-1.5 text-white focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => {
                    const current = editorRef.current;
                    if (!current) return;
                    current.config.onSave(current.value);
                    close();
                  }}
                >
                  <Check className="size-4" />
                </button>
              ) : null}
              <span role="status" className="sr-only">
                {saveCue
                  ? "Click Save comment to confirm your comment before continuing."
                  : ""}
              </span>
            </div>,
            fullscreenElement ?? document.body,
          )
        : null}
    </CommentEditorContext.Provider>
  );
}
