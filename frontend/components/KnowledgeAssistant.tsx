"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  askQuestion,
  getHealth,
  getSessionHistory,
  isBackendUnreachable,
  startNewConversation,
} from "@/lib/api";
import type {
  ChatMessage,
  DocumentMetadata,
  HistoryTurn,
  LlmProvider,
  LlmProviderHealth,
  RecentSession,
  UploadResponse,
} from "@/lib/types";
import DocumentUpload from "./DocumentUpload";
import InspectorPanel, { type InspectorView } from "./InspectorPanel";
import MessageBubble from "./MessageBubble";

type BackendStatus = "checking" | "up" | "down";

const PROVIDER_LABELS: Record<string, string> = {
  openai: "GPT-5.5 (OpenAI)",
  gemini: "Gemini (Google)",
};

function newId(): string {
  return Math.random().toString(36).slice(2);
}

// Sessions live on the server; the browser only remembers WHICH ones it has
// opened, so a reload can reopen the last one and earlier ones stay one click
// away. Storage can be unavailable (private windows, blocked site data), so
// every access is guarded and the app works without it -- just with no restore.
const ACTIVE_SESSION_KEY = "knowledge-assistant.active-session";
const RECENT_SESSIONS_KEY = "knowledge-assistant.recent-sessions";
const MAX_RECENT_SESSIONS = 10;
// Whether retrieval internals (scores, chunks, embeddings, model choice) are shown.
const DEVELOPER_VIEW_KEY = "knowledge-assistant.developer-view";

// One click to a first question once a document is ready. The first is routed
// to the summarize task; the others are ordinary questions.
const STARTER_QUESTIONS = [
  "Summarize this document",
  "What are the most important points?",
  "Explain the main ideas in simple terms",
];
// Server session ids are uuid4().hex. Anything read back from storage is
// checked against that before it is put into a request path.
const SESSION_ID_PATTERN = /^[0-9a-f]{32}$/;

function isSessionId(value: unknown): value is string {
  return typeof value === "string" && SESSION_ID_PATTERN.test(value);
}

function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch {
    // Not remembered; the session itself is unaffected.
  }
}

function loadRecentSessions(): RecentSession[] {
  try {
    const parsed: unknown = JSON.parse(readStorage(RECENT_SESSIONS_KEY) ?? "[]");
    return Array.isArray(parsed)
      ? parsed.filter((s): s is RecentSession => isSessionId(s?.session_id) && typeof s?.filename === "string")
      : [];
  } catch {
    return [];
  }
}

function saveRecentSessions(sessions: RecentSession[]): RecentSession[] {
  writeStorage(RECENT_SESSIONS_KEY, JSON.stringify(sessions));
  return sessions;
}

/** Newest first, one entry per session, capped. */
function withRecent(sessions: RecentSession[], entry: RecentSession): RecentSession[] {
  return [entry, ...sessions.filter((s) => s.session_id !== entry.session_id)].slice(0, MAX_RECENT_SESSIONS);
}

/** Make `sessionId` the one a reload reopens, and list it first. Returns the new list. */
function rememberSession(sessions: RecentSession[], sessionId: string, filename: string): RecentSession[] {
  writeStorage(ACTIVE_SESSION_KEY, sessionId);
  return saveRecentSessions(
    withRecent(sessions, { session_id: sessionId, filename, opened_at: new Date().toISOString() }),
  );
}

function historyToMessages(turns: HistoryTurn[]): ChatMessage[] {
  // Stored turns carry the answer text and its sources, not the full retrieval
  // trace, so a reopened answer shows without the per-answer debug panel.
  return turns.map((turn) => ({
    id: newId(),
    role: turn.role,
    content: turn.content,
    sources: turn.role === "assistant" ? turn.sources : undefined,
  }));
}

export default function KnowledgeAssistant() {
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");
  // Why the backend is unreachable, when the failure says (e.g. an expired
  // Vercel sign-in) -- shown instead of a generic "make sure it's running".
  const [downReason, setDownReason] = useState<string | null>(null);
  const [llmConfigured, setLlmConfigured] = useState(true);
  // Storage health is reported by /health but was previously ignored here, so a
  // dead database rendered a perfectly healthy-looking app that only failed at
  // the moment of upload. Uploading needs the database (documents, chunks and
  // vectors are all persisted), so when it is unreachable we say so up front
  // rather than letting the user pick a file and wait for a 500.
  const [storageOk, setStorageOk] = useState(true);
  // Which model answers. Sent per request; the server honours it exactly and
  // refuses by name rather than substituting the other provider. Only the NAME
  // leaves the browser — both API keys stay server-side.
  const [provider, setProvider] = useState<LlmProvider | null>(null);
  const [llmProviders, setLlmProviders] = useState<Record<string, LlmProviderHealth>>({});

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [document, setDocument] = useState<DocumentMetadata | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [recentSessions, setRecentSessions] = useState<RecentSession[]>([]);
  const restoredRef = useRef(false);
  // Bumped by every session switch (reopen or upload). A reopen that resolves
  // after a newer switch is stale and must not replace what is on screen --
  // otherwise later questions would go to the wrong conversation.
  const sessionSwitchRef = useRef(0);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [input, setInput] = useState("");
  const [asking, setAsking] = useState(false);
  // Off by default: a reader sees answers and sources; the retrieval trace,
  // inspector and model picker are one toggle away.
  const [developerView, setDeveloperView] = useState(false);
  // The sidebar is a drawer on narrow screens.
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // Which inspector view is open, or null when it is closed.
  const [inspector, setInspector] = useState<InspectorView | null>(null);

  const transcriptRef = useRef<HTMLDivElement>(null);

  const checkHealth = useCallback(async () => {
    try {
      const health = await getHealth();
      setBackendStatus("up");
      setLlmConfigured(health.llm_configured);
      setStorageOk(health.storage_ok);
      setLlmProviders(health.llm_providers ?? {});
      // The configured server default, EVEN IF IT IS UNAVAILABLE. Picking a
      // different one here would be the same silent substitution the backend
      // refuses to make — the user would get an answer from a model nobody
      // chose. An unusable default is a configuration error, and it is shown
      // as one. A choice the user has already made is never overridden.
      setProvider((current) => current ?? health.llm_default ?? null);
      setDownReason(null);
    } catch (error) {
      setDownReason(error instanceof ApiError ? error.message : null);
      setBackendStatus("down");
    }
  }, []);

  useEffect(() => {
    // One-time reachability probe of an external system (the API process) on
    // mount, not state derived from props/state — the case this lint rule
    // doesn't cover without a data-fetching library, which this project isn't
    // pulling in for a single health check.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void checkHealth();
  }, [checkHealth]);

  const openSession = useCallback(async (id: string) => {
    if (!isSessionId(id)) return;
    const switchNumber = ++sessionSwitchRef.current;
    try {
      const history = await getSessionHistory(id);
      if (switchNumber !== sessionSwitchRef.current) return;   // superseded
      setSessionId(history.session_id);
      setDocument(history.document);
      setMessages(historyToMessages(history.turns));
      setErrorBanner(null);
      setInspector(null);
      setRecentSessions((prev) => rememberSession(prev, history.session_id, history.document.filename));
    } catch (error) {
      if (switchNumber !== sessionSwitchRef.current) return;   // superseded
      if (error instanceof ApiError && error.status === 404) {
        // Gone on the server: forget it rather than offer it again.
        if (readStorage(ACTIVE_SESSION_KEY) === id) writeStorage(ACTIVE_SESSION_KEY, null);
        setRecentSessions((prev) => saveRecentSessions(prev.filter((s) => s.session_id !== id)));
        return;
      }
      setErrorBanner(error instanceof ApiError ? error.message : "Could not reopen that session.");
    }
  }, []);

  useEffect(() => {
    // Reopen the last session once the backend is known to be up. Read from
    // storage here, not in a useState initialiser, so the server render and
    // the first client render agree.
    if (backendStatus !== "up" || restoredRef.current) return;
    restoredRef.current = true;
    setRecentSessions(loadRecentSessions());
    setDeveloperView(readStorage(DEVELOPER_VIEW_KEY) === "1");
    const stored = readStorage(ACTIVE_SESSION_KEY);
    const active = isSessionId(stored) ? stored : null;
    // Same case as the health probe above: an async fetch from an external
    // system (the API) on first availability, not state derived from state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (active) void openSession(active);
  }, [backendStatus, openSession]);

  useEffect(() => {
    transcriptRef.current?.scrollTo({ top: transcriptRef.current.scrollHeight });
  }, [messages]);

  function handleIndexed(upload: UploadResponse) {
    sessionSwitchRef.current += 1;   // any reopen still in flight is now stale
    // A new upload starts a new conversation, but the previous session is KEPT:
    // it used to be deleted here (with its whole conversation). It stays in
    // "Previous sessions" and can be reopened.
    setRecentSessions((prev) => rememberSession(prev, upload.session_id, upload.document.filename));
    setSessionId(upload.session_id);
    setDocument(upload.document);
    setMessages([]);
    setErrorBanner(null);
    setInspector(null);   // the old document's chunks are no longer on screen
    setSidebarOpen(false);
  }

  async function handleNewConversation() {
    if (!sessionId) return;
    // A NEW session on the same document -- the current one keeps its history
    // and stays in "Previous sessions". (This used to erase the history.)
    const switchNumber = ++sessionSwitchRef.current;
    try {
      const next = await startNewConversation(sessionId);
      if (switchNumber !== sessionSwitchRef.current) return;   // superseded
      setRecentSessions((prev) => rememberSession(prev, next.session_id, next.document.filename));
      setSessionId(next.session_id);
      setDocument(next.document);
      setMessages([]);
      setErrorBanner(null);
      setInspector(null);
    } catch (error) {
      if (switchNumber !== sessionSwitchRef.current) return;
      setErrorBanner(error instanceof ApiError ? error.message : "Failed to start a new conversation.");
    }
  }

  function handleForgetSessions() {
    // Local only: clears what THIS browser remembers. Nothing is sent to the
    // server, so no conversation is deleted from the database.
    const confirmed = window.confirm(
      `Forget the ${recentSessions.length} session(s) remembered in this browser?\n\n` +
        "This clears their links and file names from this browser only. The conversations are " +
        "not deleted from the server, but you won't be able to reopen them from here.",
    );
    if (!confirmed) return;
    writeStorage(RECENT_SESSIONS_KEY, null);
    writeStorage(ACTIVE_SESSION_KEY, null);
    setRecentSessions([]);
  }

  function toggleDeveloperView(on: boolean) {
    setDeveloperView(on);
    writeStorage(DEVELOPER_VIEW_KEY, on ? "1" : null);
    if (!on) setInspector(null);
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void sendQuestion(input);
  }

  async function sendQuestion(text: string) {
    const question = text.trim();
    if (!question || !sessionId || asking || providerBroken) return;

    setInput("");
    setErrorBanner(null);
    setMessages((prev) => [...prev, { id: newId(), role: "user", content: question }]);
    setAsking(true);

    try {
      const result = await askQuestion(sessionId, question, provider ?? undefined);
      setMessages((prev) => [...prev, { id: newId(), role: "assistant", content: result.answer, result }]);
    } catch (error) {
      if (isBackendUnreachable(error)) {
        setDownReason(error instanceof ApiError ? error.message : null);
        setBackendStatus("down");
      }
      const message =
        error instanceof ApiError ? error.message : "Something went wrong while generating the answer.";
      setMessages((prev) => [...prev, { id: newId(), role: "error", content: message }]);
    } finally {
      setAsking(false);
    }
  }

  if (backendStatus === "down") {
    return (
      <div className="backend-down">
        <h1>Knowledge Assistant</h1>
        <p>{downReason ?? "Can't reach the API backend. Make sure it's running, then try again."}</p>
        <button
          type="button"
          onClick={() => {
            setBackendStatus("checking");
            void checkHealth();
          }}
        >
          Retry
        </button>
      </div>
    );
  }

  const documentReady = sessionId !== null;
  // Only false once health has actually reported on the selected provider;
  // unknown (still loading) must not flash an error.
  const providerBroken = provider !== null && llmProviders[provider]?.available === false;
  // The model picker is a developer setting, but it is also the way out when
  // the selected provider is down, so it is shown whenever that is the case.
  const showProviderPicker = developerView || providerBroken;

  return (
    <div className={sidebarOpen ? "app-shell sidebar-open" : "app-shell"}>
      <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} aria-hidden="true" />
      <aside className="sidebar" aria-label="Document and conversations">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">KA</span>
          <span className="brand-name">Knowledge Assistant</span>
          <button
            type="button"
            className="icon-button sidebar-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close menu"
          >
            ×
          </button>
        </div>

        <DocumentUpload
          document={document}
          onIndexed={handleIndexed}
          onError={(message) => setErrorBanner(message)}
          disabledReason={storageOk ? null : "The document store is unavailable — uploads are paused."}
          showDetails={developerView}
        />

        {documentReady && (
          <button
            type="button"
            className="primary-button"
            onClick={() => {
              setSidebarOpen(false);
              void handleNewConversation();
            }}
            disabled={messages.length === 0}
            title={messages.length === 0 ? "This conversation is still empty" : "Start over on the same document"}
          >
            + New conversation
          </button>
        )}

        {recentSessions.length > 0 && (
          <section className="recent-sessions">
            <h2>Previous sessions</h2>
            <ul>
              {recentSessions.map((s) => (
                <li key={s.session_id}>
                  <button
                    type="button"
                    onClick={() => {
                      setSidebarOpen(false);
                      void openSession(s.session_id);
                    }}
                    disabled={s.session_id === sessionId}
                    aria-current={s.session_id === sessionId ? "true" : undefined}
                    title={s.session_id === sessionId ? "Open now" : "Reopen this conversation"}
                  >
                    <span className="recent-name">{s.filename}</span>
                    <span className="recent-date">{new Date(s.opened_at).toLocaleString()}</span>
                  </button>
                </li>
              ))}
            </ul>
            <button type="button" className="link-button forget-sessions" onClick={handleForgetSessions}>
              Forget these sessions
            </button>
          </section>
        )}

        <section className="settings-panel">
          <h2>Settings</h2>
          <label className="switch-row">
            <span>
              Developer view
              <small>Retrieval scores, chunks, embeddings and model choice</small>
            </span>
            <input
              type="checkbox"
              role="switch"
              checked={developerView}
              onChange={(e) => toggleDeveloperView(e.target.checked)}
            />
          </label>
          {/* Per-request model choice. Unavailable providers are disabled
              rather than hidden, so a missing key is visible instead of
              looking like the option never existed. */}
          {showProviderPicker && (
            <label className="setting-row">
              <span>Answer with</span>
              <select
                value={provider ?? ""}
                onChange={(e) => setProvider(e.target.value as LlmProvider)}
                disabled={Object.keys(llmProviders).length === 0}
              >
                {Object.entries(llmProviders).map(([name, health]) => (
                  <option key={name} value={name} disabled={!health.available}>
                    {PROVIDER_LABELS[name] ?? name}
                    {health.available ? "" : " — not configured"}
                  </option>
                ))}
              </select>
            </label>
          )}
          {!llmConfigured && (
            <p className="warning-note">
              Answers are unavailable right now: no answer model on the server is responding.
              {developerView && (
                <>
                  {" "}
                  Questions will fail until OPENAI_API_KEY is set and accepted by OpenAI (GEMINI_API_KEY is
                  optional).
                </>
              )}
            </p>
          )}
        </section>
      </aside>

      <main className="chat-main">
        <header className="chat-header">
          <button
            type="button"
            className="icon-button menu-button"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open menu"
          >
            <MenuIcon />
          </button>
          <div className="chat-title">
            <h1>{document ? document.filename : "Knowledge Assistant"}</h1>
            <p className="subtitle">
              {document
                ? "Answers come only from this document, with sources."
                : "Ask questions about your own documents."}
            </p>
          </div>
          {/* Inspect what the document actually became. Only meaningful once
              something has been indexed. */}
          {documentReady && developerView && (
            <div className="inspector-buttons">
              <button type="button" onClick={() => setInspector("chunks")}>
                Chunks
              </button>
              <button type="button" onClick={() => setInspector("embeddings")}>
                Embeddings
              </button>
            </div>
          )}
        </header>

        {/* The selected provider cannot answer. Stated before the question is
            typed rather than after a 503, and NOT worked around by choosing a
            different model. */}
        {providerBroken && provider && (
          <div className="provider-banner" role="alert">
            <div>
              <strong>{PROVIDER_LABELS[provider] ?? provider} is not available right now.</strong>
              <p>
                Questions will fail until it is configured on the server. You can pick another model
                under Settings. That is an explicit choice, and answers will be labelled with it.
              </p>
            </div>
            <button type="button" onClick={() => void checkHealth()} aria-label="Check the connection again">
              Check again
            </button>
          </div>
        )}

        {/* The database holds every document, chunk, vector and conversation.
            Without it an upload cannot be saved, so this is stated before the
            user picks a file rather than after the request fails. */}
        {!storageOk && (
          <div className="storage-banner" role="alert">
            <div>
              <strong>The document store is unavailable.</strong>
              <p>
                Uploads are paused and conversations can&apos;t be continued until it&apos;s back.
                Answers already on screen stay readable.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void checkHealth()}
              aria-label="Check the connection again"
            >
              Check again
            </button>
          </div>
        )}

        {errorBanner && (
          <div className="error-banner" role="alert">
            {errorBanner}
            <button type="button" onClick={() => setErrorBanner(null)} aria-label="Dismiss">
              ×
            </button>
          </div>
        )}

        <div className="transcript" ref={transcriptRef}>
          {messages.length === 0 &&
            (documentReady ? (
              <div className="empty-state">
                <h2>What would you like to know?</h2>
                <p>Ask anything about this document. If the answer isn&apos;t in it, you&apos;ll be told so.</p>
                <div className="starter-questions">
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void sendQuestion(q)}
                      disabled={asking || providerBroken}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="empty-state">
                <h2>Ask questions about your documents</h2>
                <p>Answers come only from the file you upload, with citations to the exact page.</p>
                <ol className="steps">
                  <li>
                    <span>1</span>Upload a PDF, Word or text file
                  </li>
                  <li>
                    <span>2</span>Ask a question in plain English
                  </li>
                  <li>
                    <span>3</span>Check the cited pages, or get told the answer isn&apos;t there
                  </li>
                </ol>
                <button type="button" className="primary-button menu-only" onClick={() => setSidebarOpen(true)}>
                  Upload a document
                </button>
              </div>
            ))}
          {messages.map((message) => (
            <MessageBubble key={message.id} message={message} showDebug={developerView} />
          ))}
          {asking && (
            <div className="message message-assistant message-pending" role="status">
              <span className="typing-dots" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              Searching the document and writing the answer…
            </div>
          )}
        </div>

        {inspector && sessionId && (
          <InspectorPanel
            sessionId={sessionId}
            view={inspector}
            onChangeView={setInspector}
            onClose={() => setInspector(null)}
          />
        )}

        <form className="composer" onSubmit={handleSubmit}>
          <div className="composer-box">
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                // Enter sends, Shift+Enter adds a line. Not while an input
                // method is composing, or Enter would cut a word in half.
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void sendQuestion(input);
                }
              }}
              placeholder={
                providerBroken
                  ? "Select an available model under Settings to ask a question"
                  : documentReady
                    ? "Ask a question about your document…"
                    : "Upload a document to begin"
              }
              aria-label="Your question"
              disabled={!documentReady || asking || providerBroken}
            />
            <button
              type="submit"
              className="send-button"
              aria-label="Send"
              disabled={!documentReady || asking || providerBroken || !input.trim()}
            >
              <SendIcon />
            </button>
          </div>
          <p className="composer-hint">Enter to send · Shift + Enter for a new line</p>
        </form>
      </main>
    </div>
  );
}

function MenuIcon() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path d="M4 7h16M4 12h16M4 17h16" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
      <path
        d="M12 19V5m0 0-6 6m6-6 6 6"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
