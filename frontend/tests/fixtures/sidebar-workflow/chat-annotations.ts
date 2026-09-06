import {
  MESSAGE_ASSISTANT_ID,
  MESSAGE_HUMAN_ID,
  THREAD_FIRST_ID,
  type SidebarWorkflowState,
} from "./state";

export const REPEATED_CHAT_QUOTE = "Repeated target quotation";
export const CROSS_NODE_CHAT_QUOTE = "Inspect bold Unicode 🧮 carefully";
export const OLD_CHAT_QUOTE = "Earlier assistant quotation";

export function seedChatAnnotationHistory(state: SidebarWorkflowState): void {
  const assistantText = [
    `${REPEATED_CHAT_QUOTE} appears near the beginning.`,
    ...Array.from(
      { length: 16 },
      (_, index) =>
        `Paragraph ${index + 1} explains the proof in enough detail to require scrolling to the original quotation when its review row is edited.`,
    ),
    `${REPEATED_CHAT_QUOTE} appears again near the end.`,
    "Inspect **bold Unicode 🧮** carefully beside $x^2$.",
    "**Theorem 11.7** says: if $q$ is a **balanced** mirror score ($q(-t)=q(t)$), then $q$ is a fixture expression in the invented $\\mu$-coordinate: $q(t)=R(\\mu(t))$ for some synthetic expression $R$ with fixed marker coefficients.",
    "```typescript\nconst annotationExample = 2143;\n```",
    "Final selectable response text.",
  ].join("\n\n");
  state.messagesByThread[THREAD_FIRST_ID] = [
    {
      id: "44444444-4444-4444-8444-444444444439",
      role: "human",
      parts: [
        {
          id: "44444444-4444-4444-8444-444444444439:text:0",
          type: "text",
          text: "Earlier question",
          state: "done",
        },
      ],
    },
    {
      id: "44444444-4444-4444-8444-444444444440",
      role: "ai",
      parts: [
        {
          id: "44444444-4444-4444-8444-444444444440:text:0",
          type: "text",
          text: OLD_CHAT_QUOTE,
          state: "done",
        },
      ],
    },
    {
      id: MESSAGE_HUMAN_ID,
      role: "human",
      parts: [
        {
          id: `${MESSAGE_HUMAN_ID}:text:0`,
          type: "text",
          text: "Explain the annotated proof",
          state: "done",
        },
      ],
    },
    {
      id: MESSAGE_ASSISTANT_ID,
      role: "ai",
      parts: [
        {
          id: `${MESSAGE_ASSISTANT_ID}:text:0`,
          type: "text",
          text: assistantText,
          state: "done",
        },
      ],
    },
  ];
  state.canonicalRevisionsByThread[THREAD_FIRST_ID] = 2;
}
