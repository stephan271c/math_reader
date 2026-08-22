import type {
  ModelRead,
  TaskSelectionUpdate,
} from "@/lib/api-client/types.gen";

export type ReasoningEffort = NonNullable<
  TaskSelectionUpdate["reasoningEffort"]
>;

const REASONING_LABELS: Record<ReasoningEffort, string> = {
  default: "Provider default",
  none: "None",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
};

export function isReasoningEffort(value: unknown): value is ReasoningEffort {
  return typeof value === "string" && Object.hasOwn(REASONING_LABELS, value);
}

export function reasoningOptionLabel(
  kind: "effort" | "toggle",
  effort: ReasoningEffort,
): string {
  if (kind === "toggle") return effort === "none" ? "Off" : "On";
  return REASONING_LABELS[effort];
}

export function supportedReasoningEffort(
  control: ModelRead["reasoning_control"],
  preferred: ReasoningEffort | null | undefined,
): ReasoningEffort | null {
  if (!control) return null;
  return preferred && control.options.includes(preferred)
    ? preferred
    : control.default;
}
