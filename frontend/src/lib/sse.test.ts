// Unit tests for the SSE parser: split chunks, multi-event chunks, ping comments, and streamChat.

import { describe, expect, it, vi } from "vitest";
import { extractSSEBlocks, streamChat } from "./sse";

describe("extractSSEBlocks", () => {
  it("handles an event split across two chunks", () => {
    const chunk1 = 'event: token\ndata: {"te';
    const chunk2 = 'xt":"hello"}\n\n';

    const first = extractSSEBlocks(chunk1);
    expect(first.events).toEqual([]);
    expect(first.remainder).toBe(chunk1);

    const second = extractSSEBlocks(first.remainder + chunk2);
    expect(second.events).toEqual([{ event: "token", data: { text: "hello" } }]);
    expect(second.remainder).toBe("");
  });

  it("parses multiple events in a single chunk and skips : ping comments", () => {
    const raw = [
      ": ping",
      "",
      'event: trace\ndata: {"type":"cache","hit":false}',
      "",
      'event: trace\ndata: {"type":"route","route":"rag","reason":"policy"}',
      "",
      'event: token\ndata: {"text":"hi"}',
      "",
      "",
    ].join("\n");

    const parsed = extractSSEBlocks(raw);
    expect(parsed.events).toHaveLength(3);
    expect(parsed.events[0]).toEqual({ event: "trace", data: { type: "cache", hit: false } });
    expect(parsed.events[1]).toEqual({
      event: "trace",
      data: { type: "route", route: "rag", reason: "policy" },
    });
    expect(parsed.events[2]).toEqual({ event: "token", data: { text: "hi" } });
  });

  it("streams chunks end-to-end through streamChat", async () => {
    const encoder = new TextEncoder();
    const chunks = [
      ': ping\n\nevent: trace\ndata: {"type":"cache","hit":true}\n\nevent: tok',
      'en\ndata: {"text":"ok"}\n\nevent: done\ndata: {"latency_ms":5,"trace_id":"t1","cache_hit":true,"session_id":"s1"}\n\n',
    ];

    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const c of chunks) {
          controller.enqueue(encoder.encode(c));
        }
        controller.close();
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(body, { status: 200 })),
    );

    const collected = [];
    for await (const ev of streamChat({ query: "test", sessionId: null })) {
      collected.push(ev);
    }

    expect(collected.map((e) => e.event)).toEqual(["trace", "token", "done"]);
    vi.unstubAllGlobals();
  });
});
