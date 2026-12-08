"use client";

// Center chat panel: streams tokens live, renders inline `[doc, p. N]` citation badges
// (clicking highlights the matching card in TracePanel), and supports Stop + New Session.

import React, { useEffect, useRef, useState } from "react";
import type { ChatMessage } from "../lib/types";

interface ChatPanelProps {
  messages: ChatMessage[];
  isStreaming: boolean;
  error: string | null;
  sessionId: string | null;
  onSend: (query: string) => void;
  onStop: () => void;
  onNewSession: () => void;
  onSelectCitation: (docName: string, page: number) => void;
  showTrace: boolean;
  onToggleTrace: () => void;
}

// Parse inline `[doc_name.pdf, p. 2]` references into clickable React elements safely (no HTML injection).
function renderMessageContent(
  text: string,
  onSelectCitation: (docName: string, page: number) => void,
) {
  const citationRegex = /\[([^[\],]+\.pdf),\s*p\.\s*(\d+)\]/gi;
  const lines = text.split("\n");

  return lines.map((line, lineIdx) => {
    const parts: React.ReactNode[] = [];
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    citationRegex.lastIndex = 0;

    while ((match = citationRegex.exec(line)) !== null) {
      if (match.index > lastIndex) {
        parts.push(line.slice(lastIndex, match.index));
      }
      const docName = match[1].trim();
      const pageNum = Number.parseInt(match[2], 10);
      parts.push(
        <button
          key={`${lineIdx}-${match.index}`}
          type="button"
          onClick={() => onSelectCitation(docName, pageNum)}
          className="mx-0.5 inline-flex items-center rounded bg-blue-50 px-1.5 py-0.5 text-xs font-medium text-blue-700 ring-1 ring-blue-200 hover:bg-blue-100 dark:bg-blue-950/60 dark:text-blue-300 dark:ring-blue-800"
        >
          {docName}, p. {pageNum}
        </button>,
      );
      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < line.length) {
      parts.push(line.slice(lastIndex));
    }

    return (
      <p key={lineIdx} className={lineIdx > 0 ? "mt-2" : ""}>
        {parts.length > 0 ? parts : "\u00A0"}
      </p>
    );
  });
}

export function ChatPanel({
  messages,
  isStreaming,
  error,
  sessionId,
  onSend,
  onStop,
  onNewSession,
  onSelectCitation,
  showTrace,
  onToggleTrace,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    setInput("");
    onSend(trimmed);
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-white dark:bg-neutral-950">
      {/* Top bar */}
      <header className="flex items-center justify-between border-b border-neutral-200 px-4 py-3 dark:border-neutral-800">
        <div className="flex items-center gap-2 text-xs text-neutral-500">
          <span>Session:</span>
          <code className="rounded bg-neutral-100 px-1.5 py-0.5 text-[11px] text-neutral-700 dark:bg-neutral-900 dark:text-neutral-300">
            {sessionId ? sessionId.slice(0, 8) : "new"}
          </code>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onNewSession}
            disabled={isStreaming}
            className="rounded-md border border-neutral-300 px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-50 dark:border-neutral-700 dark:text-neutral-200 dark:hover:bg-neutral-900"
          >
            New session
          </button>
          <button
            type="button"
            onClick={onToggleTrace}
            className="rounded-md border border-neutral-300 px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50 dark:border-neutral-700 dark:text-neutral-200 dark:hover:bg-neutral-900"
          >
            {showTrace ? "Hide Trace" : "Show Trace"}
          </button>
        </div>
      </header>

      {/* Error banner */}
      {error && (
        <div className="border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/60 dark:text-red-300">
          {error}
        </div>
      )}

      {/* Message list */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-5">
        {messages.length === 0 ? (
          <div className="mx-auto mt-16 max-w-md text-center">
            <h2 className="text-base font-semibold text-neutral-800 dark:text-neutral-100">
              Ask about policies, orders, or refunds
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
              Try one of the sample queries on the left, upload a PDF policy, or ask a
              question that combines policy rules with live PostgreSQL data.
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-2xl rounded-xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-900"
                    : "border border-neutral-200 bg-neutral-50 text-neutral-800 dark:border-neutral-800 dark:bg-neutral-900 dark:text-neutral-100"
                }`}
              >
                {msg.content
                  ? renderMessageContent(msg.content, onSelectCitation)
                  : isStreaming && (
                      <span className="text-xs text-neutral-400">Thinking...</span>
                    )}
              </div>
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      {/* Input form */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-neutral-200 p-4 dark:border-neutral-800"
      >
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about policies, orders, refunds..."
            maxLength={2000}
            className="flex-1 rounded-lg border border-neutral-300 bg-white px-3.5 py-2 text-sm text-neutral-900 placeholder-neutral-400 focus:border-neutral-600 focus:outline-none dark:border-neutral-700 dark:bg-neutral-900 dark:text-neutral-100"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={onStop}
              className="rounded-lg bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-700"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 disabled:opacity-40 dark:bg-neutral-100 dark:text-neutral-900 dark:hover:bg-neutral-200"
            >
              Send
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
