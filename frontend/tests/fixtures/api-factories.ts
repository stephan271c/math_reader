import type { DocumentRead, ProjectRead } from "../../src/lib/api/backend";
import type {
  ChatThreadRead,
  ChatThreadSummaryRead,
  DocumentChatAnchorRead,
} from "../../src/lib/api-client/types.gen";

export const defaultMockNow = "2026-05-31T12:00:00.000Z";

export function projectFixture(id: string, name: string): ProjectRead {
  return { id, name };
}

export function documentFixture(
  id: string,
  title: string,
  status: DocumentRead["status"],
  options: {
    fileSize?: number;
    now?: string;
    projectIds?: string[];
  } = {},
): DocumentRead {
  const now = options.now ?? defaultMockNow;
  return {
    checksum_sha256: `${id}-sha256`,
    created_at: now,
    file_size: options.fileSize ?? 1234,
    id,
    original_filename: `${title}.pdf`,
    processing_progress: null,
    project_ids: options.projectIds ?? [],
    status,
    title,
    updated_at: now,
  };
}

export function threadFixture(
  id: string,
  title: string,
  preview: string | null,
  projectId: string,
  now = defaultMockNow,
): ChatThreadRead {
  return {
    created_at: now,
    id,
    preview,
    project_id: projectId,
    title,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

export function threadSummaryFixture(
  thread: ChatThreadRead,
): ChatThreadSummaryRead {
  return {
    created_at: thread.created_at,
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
}

export function chatAnchorFixture(
  id: string,
  documentId: string,
  threadId: string,
  messageId: string | null,
  now = defaultMockNow,
): DocumentChatAnchorRead {
  return {
    created_at: now,
    document_id: documentId,
    id,
    message_id: messageId,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 72, x1: 280, y0: 690, y1: 724 }],
      },
    ],
    selected_text: "Anchor theorem text",
    selection_index: null,
    sentence_indices: null,
    source_offsets: null,
    thread_id: threadId,
    updated_at: now,
  };
}

export const samplePdfBase64 =
  "JVBERi0xLjQKMSAwIG9iago8PCAvVHlwZSAvQ2F0YWxvZyAvUGFnZXMgMiAwIFIgPj4KZW5kb2JqCjIgMCBvYmoKPDwgL1R5cGUgL1BhZ2VzIC9LaWRzIFszIDAgUl0gL0NvdW50IDEgPj4KZW5kb2JqCjMgMCBvYmoKPDwgL1R5cGUgL1BhZ2UgL1BhcmVudCAyIDAgUiAvTWVkaWFCb3ggWzAgMCA2MTIgNzkyXSAvQ29udGVudHMgNCAwIFIgL1Jlc291cmNlcyA8PCAvRm9udCA8PCAvRjEgNSAwIFIgPj4gPj4gPj4KZW5kb2JqCjQgMCBvYmoKPDwgL0xlbmd0aCA3NCA+PgpzdHJlYW0KQlQgL0YxIDI0IFRmIDcyIDcyMCBUZCAoU2FtcGxlIFBERiB0ZXh0IGZvciBwZW5kaW5nIHNlbGVjdGlvbikgVGogRVQKZW5kc3RyZWFtCmVuZG9iago1IDAgb2JqCjw8IC9UeXBlIC9Gb250IC9TdWJ0eXBlIC9UeXBlMSAvQmFzZUZvbnQgL0hlbHZldGljYSA+PgplbmRvYmoKeHJlZgowIDYKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAwMDAwMDA5IDAwMDAwIG4gCjAwMDAwMDAwNTggMDAwMDAgbiAKMDAwMDAwMDExNSAwMDAwMCBuIAowMDAwMDAwMjQxIDAwMDAwIG4gCjAwMDAwMDAzNjUgMDAwMDAgbiAKdHJhaWxlcgo8PCAvUm9vdCAxIDAgUiAvU2l6ZSA2ID4+CnN0YXJ0eHJlZgo0MzUKJSVFT0YK";

export function samplePdfBuffer(): Buffer {
  return Buffer.from(samplePdfBase64, "base64");
}

function pdfBufferFromObjects(objects: readonly string[]): Buffer {
  let pdf = "%PDF-1.4\n";
  const offsets: number[] = [];
  for (const object of objects) {
    offsets.push(Buffer.byteLength(pdf, "ascii"));
    pdf += object;
  }

  const xrefStart = Buffer.byteLength(pdf, "ascii");
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += "0000000000 65535 f \n";
  for (const offset of offsets) {
    pdf += `${String(offset).padStart(10, "0")} 00000 n \n`;
  }
  pdf += `trailer\n<< /Root 1 0 R /Size ${objects.length + 1} >>\n`;
  pdf += `startxref\n${xrefStart}\n%%EOF\n`;

  return Buffer.from(pdf, "ascii");
}

export type SelectionPdfLine = Readonly<{
  text: string;
  x: number;
  y: number;
}>;

function escapePdfLiteral(text: string): string {
  return text
    .replaceAll("\\", "\\\\")
    .replaceAll("(", "\\(")
    .replaceAll(")", "\\)");
}

export function selectionPdfBuffer(lines: readonly SelectionPdfLine[]): Buffer {
  if (lines.length === 0) {
    throw new Error("Selection PDF fixtures require at least one text line.");
  }
  const stream = lines
    .map(
      ({ text, x, y }) =>
        `BT /F1 20 Tf ${x} ${y} Td (${escapePdfLiteral(text)}) Tj ET`,
    )
    .join("\n");
  const content = `${stream}\n`;
  return pdfBufferFromObjects([
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
    `4 0 obj\n<< /Length ${Buffer.byteLength(content, "ascii")} >>\nstream\n${content}endstream\nendobj\n`,
    "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
  ]);
}

export function twoPagePdfBuffer(): Buffer {
  const pageOneStream = "BT /F1 24 Tf 72 720 Td (Alpha page 1) Tj ET\n";
  const pageTwoStream = "BT /F1 24 Tf 72 720 Td (Alpha page 2) Tj ET\n";
  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n",
    `4 0 obj\n<< /Length ${Buffer.byteLength(pageOneStream, "ascii")} >>\nstream\n${pageOneStream}endstream\nendobj\n`,
    "5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n",
    `6 0 obj\n<< /Length ${Buffer.byteLength(pageTwoStream, "ascii")} >>\nstream\n${pageTwoStream}endstream\nendobj\n`,
    "7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
  ];
  return pdfBufferFromObjects(objects);
}

export function linkNavigationPdfBuffer(): Buffer {
  const pageOneStream = [
    "BT /F1 18 Tf 84 670 Td (Go to page 2) Tj ET",
    "0 0 1 RG 2 w 72 650 216 50 re S",
    "",
  ].join("\n");
  const pageTwoStream =
    "BT /F1 24 Tf 72 720 Td (Link destination page 2) Tj ET\n";
  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> /Annots [8 0 R] >>\nendobj\n",
    `4 0 obj\n<< /Length ${Buffer.byteLength(pageOneStream, "ascii")} >>\nstream\n${pageOneStream}endstream\nendobj\n`,
    "5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n",
    `6 0 obj\n<< /Length ${Buffer.byteLength(pageTwoStream, "ascii")} >>\nstream\n${pageTwoStream}endstream\nendobj\n`,
    "7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    "8 0 obj\n<< /Type /Annot /Subtype /Link /Rect [72 650 288 700] /Border [0 0 0] /Dest [5 0 R /XYZ 72 720 0] /NM (fixture-internal-link) >>\nendobj\n",
  ];
  return pdfBufferFromObjects(objects);
}
