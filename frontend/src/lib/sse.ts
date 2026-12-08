// Streaming SSE parser using fetch() + ReadableStream.
// EventSource only supports GET requests, so we POST via fetch and decode chunks incrementally.

import type { SSEEvent } from "./types";

// Parse complete SSE blocks from an incoming text buffer and return the leftover partial tail.
export function extractSSEBlocks(buffer: string): {
  events: SSEEvent[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: SSEEvent[] = [];

  for (const block of blocks) {
    const trimmed = block.trim();
    // Skip empty keepalive blocks or `: ping` comment lines
    if (!trimmed || trimmed.startsWith(":")) {
      continue;
    }

    let eventName = "";
    const dataLines: string[] = [];

    for (const rawLine of trimmed.split("\n")) {
      if (rawLine.startsWith(":")) {
        continue;
      }
      if (rawLine.startsWith("event:")) {
        eventName = rawLine.slice("event:".length).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice("data:".length).trimStart());
      }
    }

    if (!eventName || dataLines.length === 0) {
      continue;
    }

    const parsed = JSON.parse(dataLines.join("\n"));
    events.push({ event: eventName, data: parsed } as SSEEvent);
  }

  return { events, remainder };
}

// Async generator that POSTs to our Next.js proxy and yields typed SSE events one by one.
export async function* streamChat(params: {
  query: string;
  sessionId: string | null;
  signal?: AbortSignal;
  endpoint?: string;
}): AsyncGenerator<SSEEvent, void, unknown> {
  const response = await fetch(params.endpoint ?? "/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      session_id: params.sessionId,
    }),
    signal: params.signal,
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string; message?: string };
      if (errBody.detail || errBody.message) {
        message = errBody.detail ?? errBody.message ?? message;
      }
    } catch {
      // Keep status-based fallback message if body isn't JSON
    }
    throw new Error(message);
  }

  if (!response.body) {
    throw new Error("Streaming response body was empty.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const { events, remainder } = extractSSEBlocks(buffer);
      buffer = remainder;
      for (const ev of events) {
        yield ev;
      }
    }

    // Flush any trailing bytes if the stream closed right after a complete event
    buffer += decoder.decode();
    if (buffer.trim()) {
      const { events } = extractSSEBlocks(`${buffer}\n\n`);
      for (const ev of events) {
        yield ev;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
