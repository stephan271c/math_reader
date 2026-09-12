import { pdfChatDataPartSchemas } from "@/sections/chat/citations/contracts";

// AI SDK 7.0.34 types dataPartSchemas by unprefixed data-part name, but its
// stream processor performs the runtime lookup with the wire `data-*` chunk
// type. Localize both keys at this integration boundary until the pinned SDK
// converges; each incoming chunk still selects exactly one validator.
export const aiSdkPdfChatDataPartSchemas = {
  ...pdfChatDataPartSchemas,
  "data-citation-exclusions": pdfChatDataPartSchemas["citation-exclusions"],
  "data-external-source-tool-result":
    pdfChatDataPartSchemas["external-source-tool-result"],
  "data-project-documents-result":
    pdfChatDataPartSchemas["project-documents-result"],
  "data-rag-sources": pdfChatDataPartSchemas["rag-sources"],
  "data-read-file-result": pdfChatDataPartSchemas["read-file-result"],
  "data-saved-artifact-result": pdfChatDataPartSchemas["saved-artifact-result"],
  "data-statement-mention-annotations":
    pdfChatDataPartSchemas["statement-mention-annotations"],
  "data-statement-search-source":
    pdfChatDataPartSchemas["statement-search-source"],
};
