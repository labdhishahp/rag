"use client";

import ReactMarkdown from "react-markdown";
import type { ChatMessage } from "@/lib/types";
import SourcesPanel from "./SourcesPanel";

// The exact sentence the backend answers with when the documents do not
// support an answer (REFUSAL_TEXT in backend/src/prompt_builder.py). Live
// answers carry `refused`; a reopened one is recognised by this text.
const REFUSAL_TEXT = "I couldn't find enough information in the provided documents";

// Same shape as _CITATION in backend/src/rag.py: [S1], [A2], [S1, S3].
const CITATION = /\[((?:[A-Z]{1,2}\d+)(?:[,\s]+[A-Z]{1,2}\d+)*)\]/g;
const CITE_HREF = "#cite-";

/**
 * Turn "[S1, S3]" into markdown links the renderer below shows as chips.
 * Links rather than raw HTML, so react-markdown needs no HTML plugin.
 */
function withCitationLinks(text: string): string {
  return text.replace(CITATION, (_, labels: string) =>
    labels
      .split(/[,\s]+/)
      .filter(Boolean)
      .map((label) => `[${label}](${CITE_HREF}${label})`)
      .join(" "),
  );
}

/** "report.pdf — page 4 — section: Revenue" → "p. 4" (or "lines 10" for code). */
function shortSource(citation: string | undefined): string | null {
  if (!citation) return null;
  for (const part of citation.split(" — ")) {
    const match = /^(\S+) (\d+)$/.exec(part);
    if (match) return match[1] === "page" ? `p. ${match[2]}` : `${match[1]} ${match[2]}`;
  }
  return null;
}

/** The source line for an [S#] label. Comparison labels ([A#]/[B#]) are not mapped. */
function citationFor(label: string, citations: string[]): string | undefined {
  const match = /^S(\d+)$/.exec(label);
  return match ? citations[Number(match[1]) - 1] : undefined;
}

/** Source lines the answer actually cites, in order of first use. */
function citedSources(message: ChatMessage, citations: string[]): string[] {
  if (message.result) return message.result.cited_sources;
  const seen = new Set<string>();
  for (const match of message.content.matchAll(CITATION)) {
    for (const label of match[1].split(/[,\s]+/)) {
      const citation = citationFor(label, citations);
      if (citation) seen.add(citation);
    }
  }
  return [...seen];
}

export default function MessageBubble({
  message,
  showDebug,
}: {
  message: ChatMessage;
  showDebug: boolean;
}) {
  const { role, content, result } = message;

  if (role !== "assistant") {
    return (
      <div className={`message message-${role}`}>
        {role === "error" && <div className="message-role">Something went wrong</div>}
        <div className="message-content">{content}</div>
      </div>
    );
  }

  const citations = result?.source_citations ?? message.sources ?? [];
  const refused = result ? result.refused : content.trim().startsWith(REFUSAL_TEXT);
  // Typed differently from anything in the document; a reworded question may match.
  const rephraseHint = refused && !result?.corrected_query;
  const sources = refused ? [] : citedSources(message, citations);

  return (
    <div className={refused ? "message message-assistant message-refused" : "message message-assistant"}>
      {refused && <div className="refusal-title">Not found in this document</div>}
      {result?.corrected_query && (
        <p className="corrected-note">
          Searched for <em>{result.corrected_query}</em>
        </p>
      )}
      <div className="message-content markdown">
        <ReactMarkdown
          components={{
            a({ href, children }) {
              if (href?.startsWith(CITE_HREF)) {
                const label = href.slice(CITE_HREF.length);
                const citation = citationFor(label, citations);
                return (
                  <span className="cite-chip" title={citation ?? label}>
                    {shortSource(citation) ?? label}
                  </span>
                );
              }
              return (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            },
          }}
        >
          {withCitationLinks(content)}
        </ReactMarkdown>
      </div>

      {rephraseHint && (
        <p className="refusal-hint">Try rephrasing, or use words the document itself would use.</p>
      )}

      {sources.length > 0 && (
        <div className="answer-sources">
          <span className="answer-sources-label">Sources</span>
          <ul>
            {sources.map((source) => (
              <li key={source}>{source}</li>
            ))}
          </ul>
        </div>
      )}

      {showDebug && result && <SourcesPanel result={result} />}
    </div>
  );
}
