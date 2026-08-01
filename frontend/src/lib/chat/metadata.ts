import type {
  AppLineRegionPayload,
  AppPdfRegionPayload,
  ChatMessageRead,
} from "@/lib/api-client/types.gen";
import type {
  ChatMessageSelection,
  PdfChatMetadata,
  PdfChatMessage,
} from "@/lib/chat/types";
import type {
  DrawableHighlightRegion,
  HighlightBBox,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";

type PublicUiPart = NonNullable<
  NonNullable<ChatMessageRead["metadata_json"]>["ui_parts"]
>[number];
type PdfChatPart = PdfChatMessage["parts"][number];

function impossiblePublicUiPart(part: never): never {
  throw new Error(`Unhandled public chat UI part: ${JSON.stringify(part)}`);
}

function toSourceHighlightRegion(
  region: AppLineRegionPayload,
): SourceHighlightRegion {
  return {
    ...region,
    bbox_2d: region.bbox_2d as HighlightBBox | null,
  };
}

function toDrawableHighlightRegion(
  region: AppPdfRegionPayload,
): DrawableHighlightRegion {
  return {
    ...region,
    bbox_2d: region.bbox_2d as HighlightBBox,
  };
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
    case "data-statement-search-source":
      return {
        ...part,
        data: {
          ...part.data,
          targets: part.data.targets.map((target) => ({
            ...target,
            line_regions: target.line_regions.map(toSourceHighlightRegion),
            pdf_regions: target.pdf_regions.map(toDrawableHighlightRegion),
          })),
        },
      };
    case "data-rag-sources":
      return {
        ...part,
        data: {
          ...part.data,
          sources: part.data.sources.map((source) => ({
            ...source,
            line_regions: source.line_regions.map(toSourceHighlightRegion),
            pdf_regions: source.pdf_regions.map(toDrawableHighlightRegion),
          })),
        },
      };
    case "data-statement-mention-annotations":
      return part;
    case "tool-list_project_documents":
    case "tool-retrieve_project_context":
    case "tool-read_file":
    case "tool-statement_search":
      switch (part.state) {
        case "input-available":
        case "output-available":
        case "output-error":
          return part;
        default:
          return impossiblePublicUiPart(part);
      }
    default:
      return impossiblePublicUiPart(part);
  }
}

export function messageSelections(
  message: ChatMessageRead,
): ChatMessageSelection[] | undefined {
  return message.role === "human"
    ? message.metadata_json?.selections
    : undefined;
}

export function persistedUiParts(
  message: ChatMessageRead,
): PdfChatMessage["parts"] {
  return (message.metadata_json?.ui_parts ?? []).map(toPdfChatPart);
}

export function citationContext(
  message: ChatMessageRead,
): PdfChatMetadata["citation_context"] | undefined {
  const documentId =
    message.metadata_json?.citation_context?.current_pdf_document_id;
  return documentId
    ? { current_pdf_document_id: documentId.trim() }
    : undefined;
}
