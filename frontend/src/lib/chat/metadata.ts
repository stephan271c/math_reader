import type { ValidatedAssistantHistoryMessage } from "@/lib/chat/history-ingress";
import type { PdfChatMessage } from "@/lib/chat/types";

export type PublicUiPart = NonNullable<
  ValidatedAssistantHistoryMessage["parts"]
>[number];
type PdfChatPart = PdfChatMessage["parts"][number];
type PublicToolPart = Extract<PublicUiPart, { toolCallId: string }>;

function impossiblePublicUiPart(part: never): never {
  throw new Error(`Unhandled public chat UI part: ${JSON.stringify(part)}`);
}

function compactToolPart(part: PublicToolPart): PdfChatPart {
  const base = {
    type: part.type,
    toolCallId: part.toolCallId,
    ...(part.title ? { title: part.title } : {}),
  };
  switch (part.state) {
    case "input-available":
      return {
        ...base,
        state: "input-available",
        input: part.input,
      };
    case "output-available":
      return {
        ...base,
        state: "output-available",
        input: part.input,
        output: null,
      };
    case "output-error":
      return {
        ...base,
        state: "output-error",
        input: part.input,
        errorText: part.errorText,
      };
    default:
      return impossiblePublicUiPart(part);
  }
}

function toPdfChatPart(part: PublicUiPart): PdfChatPart {
  switch (part.type) {
    case "text":
      switch (part.state) {
        case "done":
          return part;
        default:
          return impossiblePublicUiPart(part);
      }
    case "reasoning":
      switch (part.state) {
        case "done":
          return part.duration_ms === undefined
            ? { type: "reasoning", text: part.text, state: "done" }
            : {
                type: "reasoning",
                text: part.text,
                state: "done",
                providerMetadata: {
                  mathReader: { durationMs: part.duration_ms },
                },
              };
        default:
          return impossiblePublicUiPart(part);
      }
    case "data-statement-search-source": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-rag-sources": {
      return {
        type: part.type,
        id: part.id,
        data: part.data,
      };
    }
    case "data-read-file-result": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-project-documents-result": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-external-source-tool-result": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-statement-mention-annotations":
      return {
        type: part.type,
        data: part.data,
      };
    case "tool-list_project_documents":
    case "tool-retrieve_project_context":
    case "tool-read_file":
    case "tool-statement_search":
    case "tool-external_source_search":
    case "tool-external_source_fetch":
    case "tool-arxiv_search":
    case "tool-arxiv_read":
      return compactToolPart(part);
    default:
      return impossiblePublicUiPart(part);
  }
}

export function validatedAssistantHistoryToPdfChatParts(
  message: ValidatedAssistantHistoryMessage,
): PdfChatMessage["parts"] {
  return message.parts.map(toPdfChatPart);
}
