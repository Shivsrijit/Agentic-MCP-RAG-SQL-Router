// Server-side proxy for polling background document indexing status.

import { NextRequest } from "next/server";

export const maxDuration = 30;
export const dynamic = "force-dynamic";

export async function GET(
  _request: NextRequest,
  context: { params: Promise<{ id: string }> },
) {
  const { id } = await context.params;
  const backendUrl = process.env.BACKEND_URL ?? "http://localhost:8000";
  const apiKey = process.env.APP_API_KEY ?? "";

  const upstream = await fetch(`${backendUrl}/api/documents/${encodeURIComponent(id)}/status`, {
    headers: {
      "X-API-Key": apiKey,
    },
    cache: "no-store",
  });

  const text = await upstream.text();
  return new Response(text, {
    status: upstream.status,
    headers: { "Content-Type": "application/json" },
  });
}
