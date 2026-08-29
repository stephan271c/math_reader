"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, LoaderCircle, RotateCcw } from "lucide-react";
import { forwardRef, useEffect, useId, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { getChatThreadContextForApi } from "@/lib/api/chat";
import {
  getLlmModelContext,
  updateLlmModelContext,
} from "@/lib/api/llm-registry";
import type {
  ChatContextBreakdown,
  ChatContextReadRoot,
  ChatContextSnapshot,
  ModelContextRead,
} from "@/lib/api-client/types.gen";
import { queryKeys } from "@/lib/query-keys";
import type { ChatThreadPresentation } from "@/sections/chat/runtime/chat-thread-presentation";
import { cn } from "@/lib/utils";

const RING_RADIUS = 16;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

export type ChatContextQueryState = Readonly<{
  data: ChatContextReadRoot | undefined;
  error: boolean;
  fetching: boolean;
  loading: boolean;
}>;

export function useChatContextQuery(
  apiUrl: string,
  presentation: ChatThreadPresentation,
): ChatContextQueryState {
  const route = presentation.modelSelection.selected?.concreteRoute ?? null;
  const threadId = presentation.canonicalThreadId;
  const revision = presentation.canonicalRevision;
  const queryIsEnabled =
    presentation.hasAcceptedHumanMessage &&
    threadId !== null &&
    revision !== null &&
    route !== null;
  const query = useQuery({
    queryKey: queryIsEnabled
      ? queryKeys.threadContext(
          threadId,
          revision,
          route.providerSlug,
          route.remoteModelId,
        )
      : (["backend", "threads", "context", "disabled"] as const),
    queryFn: ({ signal }) => {
      if (!threadId || revision === null || !route) {
        throw new Error("Chat context identity is incomplete.");
      }
      return getChatThreadContextForApi(
        apiUrl,
        threadId,
        revision,
        route.providerSlug,
        route.remoteModelId,
        { signal },
      );
    },
    enabled: queryIsEnabled,
    placeholderData: undefined,
    retry: false,
    refetchInterval: (current) => {
      const data = current.state.data;
      return presentation.activity === "running" ||
        (data?.status === "available" &&
          data.last_compaction?.status === "compacting")
        ? 1_000
        : false;
    },
  });
  return {
    data: query.data,
    error: query.isError,
    fetching: query.isFetching,
    loading:
      presentation.hasAcceptedHumanMessage &&
      (!queryIsEnabled || query.isPending),
  };
}

export function abbreviatedTokenCount(value: number): string {
  const absolute = Math.abs(value);
  const compact = (divisor: number, suffix: string) => {
    const scaled = value / divisor;
    const digits = Math.abs(scaled) >= 10 || Number.isInteger(scaled) ? 0 : 1;
    return `${scaled.toFixed(digits).replace(/\.0$/, "")}${suffix}`;
  };
  if (absolute >= 1_000_000) return compact(1_000_000, "m");
  if (absolute >= 1_000) return compact(1_000, "k");
  return value.toLocaleString();
}

export function contextUsagePercent(
  usedTokens: number,
  contextLimitTokens: number,
): number {
  return Math.round((usedTokens / contextLimitTokens) * 100);
}

type ContextIndicatorProps = Readonly<{
  modelLabel: string;
  onOpen: () => void;
  query: ChatContextQueryState;
  visible: boolean;
}>;

export const ChatContextIndicator = forwardRef<
  HTMLButtonElement,
  ContextIndicatorProps
>(function ChatContextIndicator({ modelLabel, onOpen, query, visible }, ref) {
  if (!visible) return null;
  const snapshot = query.data?.status === "available" ? query.data : null;
  const percent = snapshot
    ? contextUsagePercent(snapshot.used_tokens, snapshot.context_limit_tokens)
    : null;
  const drawnPercent =
    percent === null ? 0 : Math.min(100, Math.max(0, percent));
  const isEstimated = snapshot?.accounting_provenance === "estimated";
  const isOverflow = percent !== null && percent > 100;
  const unavailable = query.data?.status === "unavailable";
  const stateLabel = query.error
    ? "Context usage failed to load"
    : unavailable
      ? "Context usage unavailable"
      : query.loading || !snapshot
        ? "Context usage loading"
        : `${snapshot.used_tokens.toLocaleString()} of ${snapshot.context_limit_tokens.toLocaleString()} tokens used, ${percent}% used, ${100 - percent!}% left${isEstimated ? ", estimated" : ""}${isOverflow ? ", context limit exceeded" : ""}`;

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          ref={ref}
          type="button"
          aria-label={`${stateLabel}. ${modelLabel}. Open context details.`}
          className="relative inline-flex size-8 shrink-0 items-center justify-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
          onClick={onOpen}
        >
          <svg
            aria-hidden="true"
            className={cn(
              "size-7 -rotate-90",
              (query.loading || query.fetching) && !snapshot
                ? "animate-pulse"
                : null,
            )}
            data-drawn-percent={drawnPercent}
            viewBox="0 0 40 40"
          >
            <circle
              cx="20"
              cy="20"
              fill="none"
              r={RING_RADIUS}
              stroke="currentColor"
              strokeOpacity="0.2"
              strokeWidth="4"
            />
            {snapshot ? (
              <circle
                cx="20"
                cy="20"
                fill="none"
                r={RING_RADIUS}
                stroke="currentColor"
                strokeDasharray={RING_CIRCUMFERENCE}
                strokeDashoffset={RING_CIRCUMFERENCE * (1 - drawnPercent / 100)}
                strokeLinecap="round"
                strokeWidth="4"
              />
            ) : (
              <circle
                cx="20"
                cy="20"
                fill="none"
                r={RING_RADIUS}
                stroke="currentColor"
                strokeDasharray="3 5"
                strokeLinecap="round"
                strokeWidth="4"
              />
            )}
          </svg>
          {isOverflow ? (
            <span
              aria-hidden="true"
              className="absolute -right-0.5 -top-0.5 text-[10px] font-bold"
            >
              !
            </span>
          ) : null}
        </button>
      </TooltipTrigger>
      <TooltipContent align="start" className="space-y-0.5 py-2" side="top">
        <p className="font-medium">Context window</p>
        <p>
          {snapshot && percent !== null
            ? `${percent}% used (${100 - percent}% left)`
            : query.error
              ? "Usage failed to load"
              : unavailable
                ? "Usage unavailable"
                : "Loading usage…"}
        </p>
        <p>
          {snapshot
            ? `${abbreviatedTokenCount(snapshot.used_tokens)} / ${abbreviatedTokenCount(snapshot.context_limit_tokens)} tokens used`
            : modelLabel}
        </p>
      </TooltipContent>
    </Tooltip>
  );
});

type ContextDetailsProps = Readonly<{
  apiUrl: string;
  modelLabel: string;
  onBack: () => void;
  presentation: ChatThreadPresentation;
  query: ChatContextQueryState;
}>;

export function ChatContextDetails({
  apiUrl,
  modelLabel,
  onBack,
  presentation,
  query,
}: ContextDetailsProps) {
  const snapshot = query.data?.status === "available" ? query.data : null;
  return (
    <section
      aria-labelledby="chat-context-heading"
      className="flex h-full min-h-0 flex-col overflow-y-auto bg-background"
    >
      <header className="sticky top-0 z-10 flex items-center gap-3 border-b border-border bg-background px-4 py-3">
        <Button
          type="button"
          aria-label="Back to chat"
          onClick={onBack}
          size="icon"
          variant="ghost"
        >
          <ArrowLeft />
        </Button>
        <div className="min-w-0">
          <h2 id="chat-context-heading" className="font-semibold">
            Context details
          </h2>
          <p className="truncate text-sm text-muted-foreground">{modelLabel}</p>
        </div>
      </header>

      <div className="mx-auto w-full max-w-2xl space-y-6 p-5">
        {snapshot ? (
          <AvailableContextDetails
            apiUrl={apiUrl}
            modelLabel={modelLabel}
            presentation={presentation}
            query={query}
            snapshot={snapshot}
          />
        ) : (
          <ContextEmptyState query={query} />
        )}
      </div>
    </section>
  );
}

function ContextEmptyState({ query }: { query: ChatContextQueryState }) {
  const unavailable = query.data?.status === "unavailable";
  return (
    <div className="rounded-xl border border-dashed border-border p-6 text-center">
      {query.loading ? (
        <LoaderCircle className="mx-auto mb-3 size-6 animate-spin" />
      ) : null}
      <p className="font-medium">
        {query.error
          ? "Context usage could not be loaded"
          : unavailable
            ? "Context usage is unavailable"
            : "Loading context usage"}
      </p>
      <p className="mt-1 text-sm text-muted-foreground">
        {unavailable
          ? `The backend reported ${query.data.reason.replaceAll("_", " ")}.`
          : query.error
            ? "No zero-value estimate is being shown. Return to chat and try again."
            : "Waiting for canonical context accounting from the backend."}
      </p>
    </div>
  );
}

function AvailableContextDetails({
  apiUrl,
  modelLabel,
  presentation,
  query,
  snapshot,
}: Readonly<{
  apiUrl: string;
  modelLabel: string;
  presentation: ChatThreadPresentation;
  query: ChatContextQueryState;
  snapshot: ChatContextSnapshot;
}>) {
  const percent = contextUsagePercent(
    snapshot.used_tokens,
    snapshot.context_limit_tokens,
  );
  const route = presentation.modelSelection.selected?.concreteRoute;
  const breakdown = reconciledBreakdown(
    snapshot.breakdown,
    snapshot.used_tokens,
  );
  const statuses = [
    snapshot.accounting_provenance === "estimated"
      ? "Estimated usage"
      : "Provider-reported usage",
    snapshot.breakdown_provenance === "estimated"
      ? "Estimated breakdown"
      : "Exact breakdown",
    percent > 100 ? "Context limit exceeded" : null,
    query.fetching ? "Refreshing context" : null,
  ].filter(Boolean);

  return (
    <>
      <div className="flex flex-col items-center gap-3 text-center">
        <LargeUsageRing percent={percent} />
        <div>
          <p className="text-2xl font-semibold tabular-nums">
            {snapshot.used_tokens.toLocaleString()} /{" "}
            {snapshot.context_limit_tokens.toLocaleString()}
          </p>
          <p className="text-sm text-muted-foreground">tokens used</p>
        </div>
        <p className="text-sm" role="status">
          {statuses.join(" · ")}
        </p>
      </div>

      <section aria-labelledby="context-breakdown-heading">
        <h3 id="context-breakdown-heading" className="mb-3 font-semibold">
          Active context breakdown
        </h3>
        <dl className="divide-y divide-border rounded-xl border border-border px-4">
          <BreakdownRow label="Input" value={breakdown.input_tokens} />
          <BreakdownRow label="Reasoning" value={breakdown.reasoning_tokens} />
          <BreakdownRow label="Tool calls" value={breakdown.tool_call_tokens} />
          <BreakdownRow label="Output" value={breakdown.output_tokens} />
        </dl>
      </section>

      <CompactionFacts snapshot={snapshot} />

      {route ? (
        <ThresholdControls
          key={`${route.providerSlug}:${route.remoteModelId}`}
          apiUrl={apiUrl}
          modelLabel={modelLabel}
          presentation={presentation}
          snapshot={snapshot}
        />
      ) : null}
    </>
  );
}

function LargeUsageRing({ percent }: { percent: number }) {
  const drawnPercent = Math.min(100, Math.max(0, percent));
  return (
    <div className="relative flex size-36 items-center justify-center">
      <svg
        aria-hidden="true"
        className="size-full -rotate-90"
        viewBox="0 0 40 40"
      >
        <circle
          cx="20"
          cy="20"
          fill="none"
          r={RING_RADIUS}
          stroke="currentColor"
          strokeOpacity="0.15"
          strokeWidth="4"
        />
        <circle
          cx="20"
          cy="20"
          fill="none"
          r={RING_RADIUS}
          stroke="currentColor"
          strokeDasharray={RING_CIRCUMFERENCE}
          strokeDashoffset={RING_CIRCUMFERENCE * (1 - drawnPercent / 100)}
          strokeLinecap="round"
          strokeWidth="4"
        />
      </svg>
      <span className="absolute text-xl font-semibold tabular-nums">
        {percent}%
      </span>
    </div>
  );
}

export function reconciledBreakdown(
  breakdown: ChatContextBreakdown,
  usedTokens: number,
): ChatContextBreakdown {
  const values = {
    input_tokens: Math.max(0, Math.round(breakdown.input_tokens)),
    reasoning_tokens: Math.max(0, Math.round(breakdown.reasoning_tokens)),
    tool_call_tokens: Math.max(0, Math.round(breakdown.tool_call_tokens)),
    output_tokens: Math.max(0, Math.round(breakdown.output_tokens)),
  };
  const keys = [
    "input_tokens",
    "output_tokens",
    "tool_call_tokens",
    "reasoning_tokens",
  ] as const;
  let difference =
    Math.max(0, Math.round(usedTokens)) -
    Object.values(values).reduce((sum, value) => sum + value, 0);
  if (difference >= 0) {
    values.input_tokens += difference;
    return values;
  }
  for (const key of keys) {
    const reduction = Math.min(values[key], -difference);
    values[key] -= reduction;
    difference += reduction;
    if (difference === 0) break;
  }
  return values;
}

function BreakdownRow({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex items-center justify-between py-3">
      <dt>{label}</dt>
      <dd className="font-medium tabular-nums">{value.toLocaleString()}</dd>
    </div>
  );
}

function CompactionFacts({ snapshot }: { snapshot: ChatContextSnapshot }) {
  const facts = snapshot.last_compaction;
  return (
    <section aria-labelledby="compaction-status-heading">
      <h3 id="compaction-status-heading" className="mb-3 font-semibold">
        Compaction status
      </h3>
      <div className="rounded-xl border border-border p-4 text-sm">
        {facts ? (
          <div className="space-y-1">
            <p className="font-medium capitalize">{facts.status}</p>
            <p className="text-muted-foreground">
              Generation {facts.generation} · Last updated{" "}
              {new Date(facts.updated_at).toLocaleString()}
            </p>
            {facts.before_tokens !== null || facts.after_tokens !== null ? (
              <p className="tabular-nums">
                {facts.before_tokens?.toLocaleString() ?? "Unknown"} before ·{" "}
                {facts.after_tokens?.toLocaleString() ?? "Unknown"} after
              </p>
            ) : null}
            {facts.status === "failed" ? (
              <p>Compaction failed. Existing context was retained.</p>
            ) : null}
          </div>
        ) : (
          <p className="text-muted-foreground">No compaction recorded.</p>
        )}
      </div>
    </section>
  );
}

function ThresholdControls({
  apiUrl,
  modelLabel,
  presentation,
  snapshot,
}: Readonly<{
  apiUrl: string;
  modelLabel: string;
  presentation: ChatThreadPresentation;
  snapshot: ChatContextSnapshot;
}>) {
  const queryClient = useQueryClient();
  const route = presentation.modelSelection.selected!.concreteRoute!;
  const modelContextKey = queryKeys.llmModelContext(
    route.providerSlug,
    route.remoteModelId,
  );
  const modelContextQuery = useQuery({
    queryKey: modelContextKey,
    queryFn: () =>
      getLlmModelContext(apiUrl, route.providerSlug, route.remoteModelId),
  });
  const [draftThreshold, setDraftThreshold] = useState(
    snapshot.effective_compaction_threshold_tokens,
  );
  const controlId = useId();
  const savedThreshold =
    modelContextQuery.data?.effective_compaction_threshold_tokens ??
    snapshot.effective_compaction_threshold_tokens;
  const contextLimit =
    modelContextQuery.data?.context_limit_tokens ??
    snapshot.context_limit_tokens;
  const savedOverride =
    modelContextQuery.data?.compaction_threshold_tokens_override ??
    (snapshot.compaction_threshold_source === "override"
      ? snapshot.effective_compaction_threshold_tokens
      : null);

  useEffect(() => {
    if (savedThreshold === null) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- server state replaces a model-scoped draft after save/refetch.
    setDraftThreshold(savedThreshold);
  }, [savedThreshold]);

  const mutation = useMutation({
    mutationFn: (threshold: number | null) =>
      updateLlmModelContext(apiUrl, route.providerSlug, route.remoteModelId, {
        compaction_threshold_tokens_override: threshold,
      }),
    onSuccess: (updated) => {
      queryClient.setQueryData<ModelContextRead>(modelContextKey, updated);
      if (
        presentation.canonicalThreadId &&
        presentation.canonicalRevision !== null &&
        updated.effective_compaction_threshold_tokens !== null &&
        updated.compaction_threshold_source
      ) {
        queryClient.setQueryData<ChatContextReadRoot>(
          queryKeys.threadContext(
            presentation.canonicalThreadId,
            presentation.canonicalRevision,
            route.providerSlug,
            route.remoteModelId,
          ),
          (current) =>
            current?.status === "available"
              ? {
                  ...current,
                  compaction_threshold_source:
                    updated.compaction_threshold_source!,
                  effective_compaction_threshold_tokens:
                    updated.effective_compaction_threshold_tokens!,
                }
              : current,
        );
      }
    },
    onError: () => {
      setDraftThreshold(
        savedThreshold ?? snapshot.effective_compaction_threshold_tokens,
      );
      toast.error("Unable to save the compaction threshold.", {
        description: `The ${modelLabel} threshold was restored.`,
      });
    },
  });
  const compactionOwnsThread =
    snapshot.last_compaction?.status === "compacting";
  const disabled =
    presentation.modelSelection.isLocked ||
    presentation.activity === "running" ||
    compactionOwnsThread ||
    mutation.isPending ||
    modelContextQuery.isPending ||
    contextLimit === null;
  const maximum = contextLimit ?? snapshot.context_limit_tokens;
  const normalizedDraft = Math.min(maximum, Math.max(1_000, draftThreshold));
  const thresholdPercent = Math.round((normalizedDraft / maximum) * 100);

  const commit = (candidate = draftThreshold) => {
    const normalizedCandidate = Math.min(
      maximum,
      Math.max(1_000, Math.round(candidate)),
    );
    if (disabled || normalizedCandidate === savedThreshold) return;
    setDraftThreshold(normalizedCandidate);
    mutation.mutate(normalizedCandidate);
  };
  const reset = () => {
    if (disabled || savedOverride === null) return;
    mutation.mutate(null);
  };

  return (
    <section aria-labelledby={`${controlId}-heading`}>
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <h3 id={`${controlId}-heading`} className="font-semibold">
            Compaction threshold
          </h3>
          <p className="text-sm text-muted-foreground">
            {normalizedDraft.toLocaleString()} tokens ({thresholdPercent}%) ·{" "}
            {savedOverride === null ? "Model default" : "Custom override"}
          </p>
        </div>
        <Button
          type="button"
          disabled={disabled || savedOverride === null}
          onClick={reset}
          size="sm"
          variant="outline"
        >
          <RotateCcw />
          Reset to model default
        </Button>
      </div>

      {normalizedDraft > maximum * 0.9 ? (
        <p className="mb-3 rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-sm">
          Above 90%: leave enough room for the model response and tool results.
        </p>
      ) : null}
      {normalizedDraft < snapshot.used_tokens ? (
        <p className="mb-3 rounded-md border border-border bg-muted p-2 text-sm">
          Current occupancy is above this threshold. Compaction will occur
          before the next model call; changing this setting does not rewrite
          history.
        </p>
      ) : null}

      <div className="space-y-3 rounded-xl border border-border p-4">
        <label className="text-sm font-medium" htmlFor={`${controlId}-slider`}>
          Threshold slider
        </label>
        <input
          id={`${controlId}-slider`}
          aria-valuetext={`${normalizedDraft.toLocaleString()} tokens`}
          className="w-full accent-foreground"
          disabled={disabled}
          max={maximum}
          min={1_000}
          onBlur={(event) => commit(event.currentTarget.valueAsNumber)}
          onChange={(event) =>
            setDraftThreshold(event.currentTarget.valueAsNumber)
          }
          onKeyUp={(event) => {
            if (
              ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)
            ) {
              commit(event.currentTarget.valueAsNumber);
            }
          }}
          onPointerUp={(event) => commit(event.currentTarget.valueAsNumber)}
          step={1_000}
          type="range"
          value={normalizedDraft}
        />
        <label className="text-sm font-medium" htmlFor={`${controlId}-number`}>
          Exact threshold in tokens
        </label>
        <Input
          id={`${controlId}-number`}
          disabled={disabled}
          inputMode="numeric"
          max={maximum}
          min={1_000}
          onBlur={(event) => commit(event.currentTarget.valueAsNumber)}
          onChange={(event) => {
            const next = event.currentTarget.valueAsNumber;
            if (Number.isFinite(next)) setDraftThreshold(Math.round(next));
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              commit(event.currentTarget.valueAsNumber);
              event.currentTarget.blur();
            }
          }}
          step={1}
          type="number"
          value={draftThreshold}
        />
        {mutation.isPending ? (
          <p aria-live="polite" className="text-sm text-muted-foreground">
            Saving threshold…
          </p>
        ) : null}
      </div>
    </section>
  );
}
