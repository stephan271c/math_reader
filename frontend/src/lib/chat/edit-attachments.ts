import type { CreateAttachment } from "@assistant-ui/react";
import type { PdfChatMetadata } from "@/lib/chat/types";

/** Let the native edit composer recognize real context when the main text is cleared. */
export function nativeEditContextAttachments(
  messageId: string,
  metadata: PdfChatMetadata | undefined,
): CreateAttachment[] {
  return [
    ...(metadata?.selections ?? []).map((selection, index) => ({
      id: `${messageId}:selection:${index}`,
      type: "context",
      name: `PDF selection ${index + 1}`,
      content: [
        {
          type: "text" as const,
          text: selection.selected_text ?? selection.text,
        },
        ...(selection.comment
          ? [{ type: "text" as const, text: selection.comment }]
          : []),
      ],
    })),
    ...(metadata?.chat_annotations ?? []).map((annotation, index) => ({
      id: `${messageId}:annotation:${annotation.id}`,
      type: "context",
      name: `${annotation.source_role === "artifact" ? "Artifact" : "Chat"} annotation ${index + 1}`,
      content: [
        { type: "text" as const, text: annotation.selected_text },
        ...(annotation.comment
          ? [{ type: "text" as const, text: annotation.comment }]
          : []),
      ],
    })),
  ];
}
