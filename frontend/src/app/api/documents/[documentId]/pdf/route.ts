import { NextRequest } from "next/server";

import { buildDocumentPdfUrl } from "@/lib/api-routes";
import { DEFAULT_API_URL } from "@/lib/chat-config";

const UUID_FORMAT =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export async function GET(
  _request: NextRequest,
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

  const upstreamUrl = buildDocumentPdfUrl(DEFAULT_API_URL, {
    document_id: documentId,
  });

  const upstreamResponse = await fetch(upstreamUrl, {
    cache: "no-store",
  });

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
