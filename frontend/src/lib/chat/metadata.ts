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
    callProviderMetadata: { mathReader: { partId: part.id } },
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

function toPdfChatPart(
  part: PublicUiPart,
  partIndexById: ReadonlyMap<string, number>,
): PdfChatPart {
  switch (part.type) {
    case "text":
      return {
        type: "text",
        text: part.text,
        state: part.state,
        providerMetadata: { mathReader: { partId: part.id } },
      };
    case "reasoning":
      return {
        type: "reasoning",
        text: part.text,
        state: part.state,
        providerMetadata: {
          mathReader: {
            partId: part.id,
            ...(part.duration_ms === undefined
              ? {}
              : { durationMs: part.duration_ms }),
          },
        },
      };
    case "data-citation-exclusions": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-statement-search-source": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-rag-sources": {
      return { type: part.type, id: part.id, data: part.data };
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
    case "data-saved-artifact-result": {
      return { type: part.type, id: part.id, data: part.data };
    }
    case "data-statement-mention-annotations":
      return {
        type: part.type,
        id: part.id,
        data: {
          occurrences: part.data.occurrences.map((occurrence) => {
            const textPartIndex = partIndexById.get(occurrence.text_part_id);
            if (textPartIndex === undefined) {
              throw new Error(
                "Statement mention references an unknown stored text part",
              );
            }
            const { text_part_id: _textPartId, ...rest } = occurrence;
            return { ...rest, text_part_index: textPartIndex };
          }),
        },
      };
    case "tool-list_project_documents":
    case "tool-ls":
    case "tool-read_file":
    case "tool-write_file":
    case "tool-edit_file":
    case "tool-grep":
    case "tool-task":
    case "tool-write_todos":
    case "tool-search_project":
    case "tool-read_source":
    case "tool-search_statements":
    case "tool-search_external_sources":
    case "tool-search_arxiv":
    case "tool-unavailable":
      return compactToolPart(part);
    default:
      return impossiblePublicUiPart(part);
  }
}

export function validatedAssistantHistoryToPdfChatParts(
  message: Pick<ValidatedAssistantHistoryMessage, "parts">,
): PdfChatMessage["parts"] {
  const partIndexById = new Map(
    message.parts.map((part, index) => [part.id, index]),
  );
  return message.parts.map((part) => toPdfChatPart(part, partIndexById));
}
