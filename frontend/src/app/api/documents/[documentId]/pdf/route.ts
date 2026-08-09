import { NextRequest } from "next/server";

import { createClient } from "@/lib/api-client/client";
import type { GetDocumentPdfData } from "@/lib/api-client/types.gen";
import { DEFAULT_API_URL } from "@/lib/chat/config";

const UUID_FORMAT =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const documentPdfRouteTemplate: GetDocumentPdfData["url"] =
  "/api/v1/documents/{document_id}/pdf";

function buildDocumentPdfUpstreamUrl(
  apiUrl: string,
  documentId: string,
): string {
  const path: GetDocumentPdfData["path"] = { document_id: documentId };

  return createClient({ baseUrl: apiUrl }).buildUrl({
    path,
    url: documentPdfRouteTemplate,
  });
}

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ documentId: string }> },
) {
  const { documentId } = await context.params;

  if (!UUID_FORMAT.test(documentId)) {
    return new Response("Invalid document ID.", {
      status: 400,
      headers: {
        "content-type": "text/plain",
      },
    });
  }

  const upstreamUrl = buildDocumentPdfUpstreamUrl(DEFAULT_API_URL, documentId);

  let upstreamResponse: Response;
  try {
    upstreamResponse = await fetch(upstreamUrl, {
      cache: "no-store",
      signal: request.signal,
    });
  } catch {
    return new Response("Failed to fetch document PDF.", {
      status: 502,
      headers: {
        "content-type": "text/plain",
      },
    });
  }

  if (!upstreamResponse.ok) {
    return new Response(await upstreamResponse.text(), {
      status: upstreamResponse.status,
      headers: {
        "content-type":
          upstreamResponse.headers.get("content-type") || "text/plain",
      },
    });
  }

  return new Response(upstreamResponse.body, {
    status: upstreamResponse.status,
    headers: {
      "cache-control": "no-store",
      "content-disposition":
        upstreamResponse.headers.get("content-disposition") || "inline",
      "content-type":
        upstreamResponse.headers.get("content-type") || "application/pdf",
    },
  });
}
