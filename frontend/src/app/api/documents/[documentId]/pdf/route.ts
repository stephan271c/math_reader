import { NextRequest } from "next/server";

import { DEFAULT_API_URL } from "@/lib/chat-config";

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ documentId: string }> },
) {
  const { documentId } = await context.params;
  const upstreamApiUrl =
    request.nextUrl.searchParams.get("apiUrl") || DEFAULT_API_URL;
  const upstreamUrl = `${upstreamApiUrl}/api/v1/documents/${documentId}/pdf`;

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

  return new Response(await upstreamResponse.arrayBuffer(), {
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
