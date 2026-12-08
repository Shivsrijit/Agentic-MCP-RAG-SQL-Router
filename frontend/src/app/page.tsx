"use client";

// Main three-pane workspace: UploadSidebar (left), ChatPanel (center), TracePanel (right).

import React, { useRef, useState } from "react";
import { ChatPanel } from "../components/ChatPanel";
import { TracePanel } from "../components/TracePanel";
import { UploadSidebar } from "../components/UploadSidebar";
import { streamChat } from "../lib/sse";
import { EMPTY_TRACE_STATE, type ChatMessage, type TraceState } from "../lib/types";

export default function HomePage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trace, setTrace] = useState<TraceState>(EMPTY_TRACE_STATE);
  const [showTrace, setShowTrace] = useState(true);
  const [highlightedCitation, setHighlightedCitation] = useState<{
    docName: string;
    page: number;
  } | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  function handleStop() {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }

  function handleNewSession() {
    handleStop();
    setMessages([]);
    setSessionId(null);
    setTrace(EMPTY_TRACE_STATE);
    setError(null);
    setHighlightedCitation(null);
  }

  async function handleSend(query: string) {
    setError(null);
    setHighlightedCitation(null);
    setTrace(EMPTY_TRACE_STATE);

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
    };
    const assistantId = `a-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      for await (const ev of streamChat({
        query,
        sessionId,
        signal: controller.signal,
      })) {
        if (ev.event === "trace") {
          const payload = ev.data;
          setTrace((prev) => {
            if (payload.type === "cache") {
              return { ...prev, cacheHit: payload.hit };
            }
            if (payload.type === "route") {
              return { ...prev, route: payload.route, routeReason: payload.reason };
            }
            if (payload.type === "sql" || payload.type === "retrieval") {
              return { ...prev, toolEvents: [...prev.toolEvents, payload] };
            }
            if (payload.type === "replan") {
              return {
                ...prev,
                replans: [
                  ...prev.replans,
                  { reason: payload.reason, replans_used: payload.replans_used },
                ],
              };
            }
            if (payload.type === "limit_reached") {
              return { ...prev, limitReached: payload.limit };
            }
            return prev;
          });
        } else if (ev.event === "plan") {
          setTrace((prev) => ({ ...prev, plan: ev.data.steps }));
        } else if (ev.event === "citation") {
          setTrace((prev) => ({ ...prev, citations: ev.data.citations }));
        } else if (ev.event === "token") {
          const tokenText = ev.data.text;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, content: m.content + tokenText } : m,
            ),
          );
        } else if (ev.event === "done") {
          setSessionId(ev.data.session_id);
          setTrace((prev) => ({
            ...prev,
            latencyMs: ev.data.latency_ms,
            traceId: ev.data.trace_id,
            cacheHit: ev.data.cache_hit,
          }));
        } else if (ev.event === "error") {
          setError(ev.data.message);
        }
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        // User pressed Stop; keep partial streamed answer intact
      } else {
        setError(err instanceof Error ? err.message : "Streaming failed.");
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }

  return (
    <main className="flex h-screen flex-col overflow-hidden lg:flex-row">
      <UploadSidebar onSendSample={(q) => void handleSend(q)} disabled={isStreaming} />
      <ChatPanel
        messages={messages}
        isStreaming={isStreaming}
        error={error}
        sessionId={sessionId}
        onSend={(q) => void handleSend(q)}
        onStop={handleStop}
        onNewSession={handleNewSession}
        onSelectCitation={(docName, page) => {
          setShowTrace(true);
          setHighlightedCitation({ docName, page });
        }}
        showTrace={showTrace}
        onToggleTrace={() => setShowTrace((s) => !s)}
      />
      {showTrace && (
        <TracePanel trace={trace} highlightedCitation={highlightedCitation} />
      )}
    </main>
  );
}
