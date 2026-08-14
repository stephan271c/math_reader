import type { ChatAssistantHistoryMessageRead } from "@/lib/api-client/types.gen";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  decodeRagSourcesData,
  decodeStatementSearchSourceData,
  statementMentionAnnotationsDataSchema,
} from "@/sections/chat/citations/contracts";

export type PublicUiPart = NonNullable<
  ChatAssistantHistoryMessageRead["parts"]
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
  if (typeof part.input?.summary !== "string") {
    throw new Error("Public tool part is missing its display input summary");
  }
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
    case "step-start":
      return part;
    case "text":
    case "reasoning":
      switch (part.state) {
        case "done":
          return part;
        default:
          return impossiblePublicUiPart(part);
      }
    case "data-statement-search-source": {
      const data = decodeStatementSearchSourceData(part.data);
      if (!data || !part.id) {
        throw new Error("Invalid public statement-search citation part");
      }
      return { type: part.type, id: part.id, data };
    }
    case "data-rag-sources": {
      const data = decodeRagSourcesData(part.data);
      if (!data || !part.id) {
        throw new Error("Invalid public RAG citation part");
      }
      return {
        type: part.type,
        id: part.id,
        data,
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
        data: statementMentionAnnotationsDataSchema.parse(part.data),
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

export function publicUiPartsToPdfChatParts(
  parts: readonly PublicUiPart[],
): PdfChatMessage["parts"] {
  return parts.map(toPdfChatPart);
}
