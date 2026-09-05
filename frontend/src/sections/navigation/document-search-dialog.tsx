"use client";

import {
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent,
  type RefObject,
} from "react";
import { FileText, Search } from "lucide-react";

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { backendClient } from "@/lib/api/client";
import { searchProjectDocuments } from "@/lib/api-client/sdk.gen";
import type { ProjectDocumentSearchResultRead } from "@/lib/api-client/types.gen";
import { cn } from "@/lib/utils";

const SEARCH_DEBOUNCE_MS = 200;
const SEARCH_RESULT_LIMIT = 10;

export type DocumentSearchScope = Readonly<{
  projectId: string;
  projectName: string;
}>;

type ResultState = Readonly<{
  results: ProjectDocumentSearchResultRead[];
  scopeKey: string;
  nextCursor: string | null;
}>;

export function DocumentSearchDialog({
  apiUrl,
  open,
  restoreFocusRef,
  scope,
  onOpenChange,
  onSelectResult,
}: {
  apiUrl: string;
  open: boolean;
  restoreFocusRef: RefObject<HTMLElement | null>;
  scope: DocumentSearchScope;
  onOpenChange: (open: boolean) => void;
  onSelectResult: (document: ProjectDocumentSearchResultRead) => Promise<void>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const activeOptionRef = useRef<HTMLButtonElement>(null);
  const requestVersionRef = useRef(0);
  const listboxId = useId();
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const [keyboardNavigationVersion, setKeyboardNavigationVersion] = useState(0);
  const [resultState, setResultState] = useState<ResultState>({
    results: [],
    scopeKey: "",
    nextCursor: null,
  });
  const [requestState, setRequestState] = useState<
    "idle" | "loading" | "success" | "error"
  >("idle");
  const [retryNonce, setRetryNonce] = useState(0);
  const [cursor, setCursor] = useState<string | null>(null);
  const scopeKey = JSON.stringify([scope.projectId, query]);
  const results = resultState.scopeKey === scopeKey ? resultState.results : [];

  useEffect(() => {
    if (!open) {
      requestVersionRef.current += 1;
      return;
    }

    const requestVersion = ++requestVersionRef.current;
    const controller = new AbortController();
    const delay = cursor || query.length === 0 ? 0 : SEARCH_DEBOUNCE_MS;

    const timeoutId = window.setTimeout(() => {
      setRequestState("loading");
      void searchProjectDocuments({
        client: backendClient(apiUrl),
        query: {
          limit: SEARCH_RESULT_LIMIT,
          cursor: cursor ?? undefined,
          q: query.length === 0 ? undefined : query,
        },
        path: { project_id: scope.projectId },
        signal: controller.signal,
      })
        .then((nextResults) => {
          if (
            controller.signal.aborted ||
            requestVersionRef.current !== requestVersion
          ) {
            return;
          }
          setResultState((current) => ({
            results:
              cursor && current.scopeKey === scopeKey
                ? [...current.results, ...nextResults.items]
                : nextResults.items,
            nextCursor: nextResults.next_cursor ?? null,
            scopeKey,
          }));
          if (!cursor) setActiveIndex(0);
          setRequestState("success");
        })
        .catch(() => {
          if (
            controller.signal.aborted ||
            requestVersionRef.current !== requestVersion
          ) {
            return;
          }
          setRequestState("error");
        });
    }, delay);

    return () => {
      window.clearTimeout(timeoutId);
      controller.abort();
    };
  }, [apiUrl, open, query, retryNonce, scope.projectId, scopeKey, cursor]);

  useEffect(() => {
    if (keyboardNavigationVersion === 0) return;
    activeOptionRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [keyboardNavigationVersion]);

  const close = () => {
    setQuery("");
    setCursor(null);
    setActiveIndex(0);
    setResultState({ results: [], scopeKey: "", nextCursor: null });
    setRequestState("idle");
    onOpenChange(false);
  };

  const selectResult = (
    result: ProjectDocumentSearchResultRead | undefined,
  ) => {
    if (!result) return;
    close();
    void onSelectResult(result);
  };

  const handleInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (results.length === 0) return;
      setActiveIndex((index) => (index + 1) % results.length);
      setKeyboardNavigationVersion((version) => version + 1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (results.length === 0) return;
      setActiveIndex((index) => (index - 1 + results.length) % results.length);
      setKeyboardNavigationVersion((version) => version + 1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      selectResult(results[activeIndex]);
    }
  };

  const activeOptionId = results[activeIndex]
    ? `${listboxId}-option-${activeIndex}`
    : undefined;
  const loadingWithResults = requestState === "loading" && results.length > 0;

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) close();
      }}
    >
      <DialogContent
        className="flex max-h-[min(32rem,calc(100vh-2rem))] w-[calc(100%-2rem)] max-w-xl flex-col gap-0 overflow-hidden p-0"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          restoreFocusRef.current?.focus();
        }}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          inputRef.current?.focus();
        }}
      >
        <DialogTitle className="sr-only">Search documents</DialogTitle>
        <DialogDescription className="sr-only">
          Search titles, filenames, and concepts from the first part of each
          document.
        </DialogDescription>

        <div className="relative border-b p-3 pr-12">
          <Search className="pointer-events-none absolute left-6 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            ref={inputRef}
            aria-activedescendant={activeOptionId}
            aria-controls={listboxId}
            aria-label="Search document titles and concepts"
            aria-expanded="true"
            aria-haspopup="listbox"
            className="border-0 bg-transparent pl-9 shadow-none focus-visible:ring-0"
            placeholder={`Search document titles and concepts in ${scope.projectName}…`}
            role="combobox"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setCursor(null);
              setActiveIndex(0);
              setRequestState("idle");
            }}
            onKeyDown={handleInputKeyDown}
          />
        </div>

        <div className="flex min-h-52 flex-col overflow-hidden p-2">
          <div className="flex items-center justify-between gap-3 px-2 py-1.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Documents
            </h3>
            {loadingWithResults ? (
              <span className="text-xs text-muted-foreground" role="status">
                Updating results…
              </span>
            ) : null}
          </div>

          <div
            id={listboxId}
            aria-label="Document search results"
            className="min-h-0 flex-1 overflow-y-auto"
            role="listbox"
          >
            {results.map((result, index) => (
              <button
                id={`${listboxId}-option-${index}`}
                key={result.id}
                ref={index === activeIndex ? activeOptionRef : undefined}
                type="button"
                aria-selected={index === activeIndex}
                className={cn(
                  "flex w-full items-start gap-3 rounded-lg px-3 py-2 text-left outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand/35",
                  index === activeIndex
                    ? "bg-accent text-accent-foreground"
                    : "hover:bg-muted",
                )}
                role="option"
                onClick={() => selectResult(result)}
                onFocus={() => setActiveIndex(index)}
                onMouseMove={() => setActiveIndex(index)}
              >
                <FileText className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">
                    {result.title}
                  </span>
                  <span className="block truncate text-xs text-muted-foreground">
                    {result.original_filename}
                    {result.arxiv_id ? ` · arXiv:${result.arxiv_id}` : ""}
                  </span>
                </span>
              </button>
            ))}

            {requestState === "loading" && results.length === 0 ? (
              <p
                className="px-3 py-8 text-center text-sm text-muted-foreground"
                role="status"
              >
                Loading documents…
              </p>
            ) : null}
            {requestState === "success" && results.length === 0 ? (
              <p
                className="px-3 py-8 text-center text-sm text-muted-foreground"
                role="status"
              >
                No documents found.
              </p>
            ) : null}
            {requestState === "error" ? (
              <div
                className="flex items-center justify-between gap-3 px-3 py-3"
                role="alert"
              >
                <p className="text-sm text-destructive">
                  Document search failed. Edit your search or try again.
                </p>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => setRetryNonce((nonce) => nonce + 1)}
                >
                  Retry
                </Button>
              </div>
            ) : null}
          </div>
          {resultState.scopeKey === scopeKey && resultState.nextCursor ? (
            <Button
              type="button"
              variant="outline"
              disabled={requestState === "loading"}
              onClick={() => {
                setRequestState("loading");
                setCursor(resultState.nextCursor);
                setRetryNonce((nonce) => nonce + 1);
              }}
            >
              {requestState === "loading"
                ? "Loading documents…"
                : "Load more results"}
            </Button>
          ) : null}
          <p className="px-3 pt-2 text-xs text-muted-foreground">
            Concepts come from the first part of each document. Search matches
            word prefixes.
          </p>
        </div>
      </DialogContent>
    </Dialog>
  );
}
