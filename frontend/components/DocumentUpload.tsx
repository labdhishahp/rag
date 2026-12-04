"use client";

import { useRef, useState } from "react";
import { ApiError, uploadDocument } from "@/lib/api";
import type { DocumentMetadata, UploadResponse } from "@/lib/types";

// Mirrors document_loader.SUPPORTED_EXTENSIONS. The backend re-validates; this
// only narrows the file picker.
const ACCEPT = ".pdf,.docx,.py,.js,.ts,.jsx,.tsx,.md,.txt";

export default function DocumentUpload({
  document,
  onIndexed,
  onError,
  disabledReason = null,
  showDetails = false,
}: {
  document: DocumentMetadata | null;
  onIndexed: (upload: UploadResponse) => void;
  onError: (message: string) => void;
  /** When set, uploading is blocked and this explains why. */
  disabledReason?: string | null;
  /** Developer view: also show the embedding size. */
  showDetails?: boolean;
}) {
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const disabled = uploading || disabledReason !== null;

  async function handleFile(file: File) {
    setFileName(file.name);
    setUploading(true);
    try {
      const result = await uploadDocument(file);
      onIndexed(result);
    } catch (error) {
      const message = error instanceof ApiError ? error.message : "Failed to upload the document.";
      onError(message);
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  return (
    <section className="document-panel">
      <h2>Document</h2>

      {!uploading && document && (
        <div className="document-card">
          <FileIcon />
          <div className="document-card-text">
            <strong title={document.filename}>{document.filename}</strong>
            <span>
              {document.page_count} {document.page_label}
              {document.page_count === 1 ? "" : "s"} · {document.chunk_count} passages
              {showDetails && <> · {document.embedding_dimension}-d embeddings</>}
            </span>
          </div>
          <span className="ready-dot" title="Indexed and ready" aria-label="Ready" />
        </div>
      )}

      {uploading ? (
        <div className="dropzone is-busy" role="status">
          <strong className="dropzone-title">Indexing {fileName ?? "document"}…</strong>
          <span className="dropzone-hint">Reading, splitting and embedding. This usually takes a few seconds.</span>
          <div className="progress-track" aria-hidden="true">
            <div className="progress-bar" />
          </div>
        </div>
      ) : (
        <label
          className={`dropzone${dragging ? " is-dragging" : ""}${disabledReason ? " is-disabled" : ""}`}
          onDragOver={(e) => {
            if (disabled) return;
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file && !disabled) void handleFile(file);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            className="visually-hidden"
            accept={ACCEPT}
            disabled={disabled}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
          />
          <UploadIcon />
          <span className="dropzone-title">
            {disabledReason ? "Upload unavailable" : document ? "Upload another file" : "Drop a file or click to browse"}
          </span>
          <span className="dropzone-hint">PDF, Word, Markdown, text or code · up to 4 MB</span>
        </label>
      )}

      {disabledReason && <p className="warning-note">{disabledReason}</p>}
    </section>
  );
}

function UploadIcon() {
  return (
    <svg className="dropzone-icon" viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
      <path
        d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function FileIcon() {
  return (
    <svg className="document-card-icon" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path
        d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5Zm0 0v5h5M9 13h6M9 17h4"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
