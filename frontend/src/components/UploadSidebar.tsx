"use client";

// Left sidebar: drag-and-drop PDF uploader (polling status until indexed/failed)
// plus one-click sample query buttons for RAG, SQL, and Hybrid demos.

import React, { useRef, useState } from "react";

interface UploadSidebarProps {
  onSendSample: (query: string) => void;
  disabled: boolean;
}

interface UploadItem {
  id: string;
  name: string;
  status: "queued" | "processing" | "indexed" | "failed";
  error?: string | null;
}

const SAMPLE_QUERIES: Array<{ label: string; tag: string; query: string }> = [
  {
    label: "RAG (Policy)",
    tag: "POL-RET-14",
    query: "What is our refund policy for electronics opened after 14 days?",
  },
  {
    label: "SQL (Analytics)",
    tag: "Postgres",
    query: "How many refunds were issued last month, and what was the total amount?",
  },
  {
    label: "Hybrid (RAG + SQL)",
    tag: "Flagship",
    query:
      "Which customers had refunds exceeding $200 last month, and did any of those violate our standard electronics return policy?",
  },
];

export function UploadSidebar({ onSendSample, disabled }: UploadSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);

  async function pollStatus(documentId: string) {
    for (let attempt = 0; attempt < 40; attempt += 1) {
      await new Promise((r) => setTimeout(r, 1200));
      try {
        const res = await fetch(`/api/documents/${encodeURIComponent(documentId)}/status`);
        if (!res.ok) continue;
        const data = (await res.json()) as {
          status: UploadItem["status"];
          error?: string | null;
        };
        setUploads((prev) =>
          prev.map((item) =>
            item.id === documentId
              ? { ...item, status: data.status, error: data.error }
              : item,
          ),
        );
        if (data.status === "indexed" || data.status === "failed") {
          return;
        }
      } catch {
        // Keep polling briefly on transient hiccups
      }
    }
  }

  async function handleFile(file: File) {
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith(".pdf") && file.type !== "application/pdf") {
      setUploadError("Please select a PDF file.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = (await res.json()) as {
        document_id?: string;
        status?: UploadItem["status"];
        detail?: string;
      };
      if (!res.ok || !data.document_id) {
        setUploadError(data.detail ?? `Upload failed (${res.status})`);
        return;
      }

      const newItem: UploadItem = {
        id: data.document_id,
        name: file.name,
        status: data.status ?? "queued",
      };
      setUploads((prev) => [newItem, ...prev]);
      void pollStatus(data.document_id);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    }
  }

  return (
    <aside className="flex h-full w-full flex-col gap-5 border-b border-neutral-200 bg-neutral-50 p-4 dark:border-neutral-800 dark:bg-neutral-900/60 lg:w-72 lg:border-b-0 lg:border-r">
      <div>
        <h1 className="text-sm font-semibold tracking-tight text-neutral-900 dark:text-neutral-100">
          E-Commerce Ops Copilot
        </h1>
        <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
          Hybrid Qdrant RAG + Read-only PostgreSQL over MCP
        </p>
      </div>

      {/* Drag-and-drop PDF uploader */}
      <div>
        <div className="mb-2 text-xs font-medium uppercase tracking-wider text-neutral-500">
          Knowledge Base PDFs
        </div>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) void handleFile(dropped);
          }}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
          }}
          className={`cursor-pointer rounded-lg border-2 border-dashed p-4 text-center text-xs transition ${
            dragging
              ? "border-neutral-900 bg-neutral-100 dark:border-neutral-100 dark:bg-neutral-800"
              : "border-neutral-300 hover:border-neutral-400 dark:border-neutral-700 dark:hover:border-neutral-500"
          }`}
        >
          <p className="font-medium text-neutral-700 dark:text-neutral-200">
            Drop a PDF here or click to upload
          </p>
          <p className="mt-1 text-[11px] text-neutral-500">
            Indexed into Qdrant (dense + BM25)
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf,.pdf"
            className="hidden"
            onChange={(e) => {
              const selected = e.target.files?.[0];
              if (selected) void handleFile(selected);
              e.target.value = "";
            }}
          />
        </div>
        {uploadError && (
          <p className="mt-2 rounded bg-red-50 px-2 py-1 text-xs text-red-700 dark:bg-red-950/60 dark:text-red-300">
            {uploadError}
          </p>
        )}
        {uploads.length > 0 && (
          <ul className="mt-2 space-y-1.5">
            {uploads.map((item) => (
              <li
                key={item.id}
                className="flex items-center justify-between rounded border border-neutral-200 bg-white px-2.5 py-1.5 text-xs dark:border-neutral-800 dark:bg-neutral-900"
              >
                <span className="truncate pr-2 text-neutral-700 dark:text-neutral-200">
                  {item.name}
                </span>
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                    item.status === "indexed"
                      ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
                      : item.status === "failed"
                        ? "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300"
                        : "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300"
                  }`}
                >
                  {item.status}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Sample query shortcuts */}
      <div className="flex-1 overflow-y-auto">
        <div className="mb-2 text-xs font-medium uppercase tracking-wider text-neutral-500">
          Sample Queries
        </div>
        <div className="space-y-2">
          {SAMPLE_QUERIES.map((sample) => (
            <button
              key={sample.label}
              type="button"
              disabled={disabled}
              onClick={() => onSendSample(sample.query)}
              className="w-full rounded-lg border border-neutral-200 bg-white p-2.5 text-left transition hover:border-neutral-400 disabled:opacity-50 dark:border-neutral-800 dark:bg-neutral-900 dark:hover:border-neutral-600"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-neutral-800 dark:text-neutral-100">
                  {sample.label}
                </span>
                <span className="rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] text-neutral-600 dark:bg-neutral-800 dark:text-neutral-300">
                  {sample.tag}
                </span>
              </div>
              <p className="mt-1 line-clamp-2 text-[11px] text-neutral-500 dark:text-neutral-400">
                {sample.query}
              </p>
            </button>
          ))}
        </div>
      </div>
    </aside>
  );
}
