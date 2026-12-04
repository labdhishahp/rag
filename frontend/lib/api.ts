// Typed HTTP client for the Knowledge Assistant API. The frontend never
// imports Python RAG modules directly — every RAG capability is reached
// through these calls, over the boundary defined in backend/api/.

import type {
  ChatResponse,
  LlmProvider,
  ChunkEmbedding,
  ChunksResponse,
  HealthResponse,
  NewConversationResponse,
  SessionHistoryResponse,
  UploadResponse,
} from "./types";

// Same-origin: every call goes to this app's own route handler, which adds the
// API key server-side and forwards to Python (app/api/[...path]/route.ts).
//
// Deliberately not the backend URL. Pointing the browser straight at Python
// would mean shipping the API key in the bundle, where anyone can read it, and
// would put CORS back in the way. It also means the backend address is a
// server-side setting (BACKEND_URL) rather than one baked in at build time.
//
// The paths below are RESOURCE paths with no /api prefix of their own — this
// constant supplies it exactly once. Writing "/api/documents" here as well
// produced "/api/api/documents", which the proxy dutifully forwarded to a
// backend route that does not exist.
const API_BASE_URL = "/api";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** True when the request never reached a server at all (offline, wrong port, CORS). */
export function isBackendUnreachable(error: unknown): boolean {
  return error instanceof ApiError && error.status === 0;
}

// Every vercel.app address of this project EXCEPT the public production domain
// sits behind Vercel Deployment Protection. Once the Vercel sign-in for such an
// address lapses, API calls are answered with a redirect to vercel.com (or a
// bare 401), never reaching this app. Followed automatically, that redirect is
// cross-origin and has no CORS headers, so fetch() rejected with a network
// error -- reported as "the backend is not running", which was never the case.
const SIGN_IN_EXPIRED =
  "This page is open on a protected Vercel address and your Vercel sign-in for it has expired. " +
  "Reload the page to sign in again, or open the app from its public production address.";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    // "manual": a redirect comes back as a response we can recognise, instead
    // of being followed into a cross-origin failure. This API never redirects.
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, redirect: "manual" });
  } catch {
    throw new ApiError(
      "Can't reach the Knowledge Assistant API. Check your connection and try again.",
      0,
    );
  }

  // Browsers expose a manual redirect as type "opaqueredirect" with status 0.
  if (response.type === "opaqueredirect" || (response.status >= 300 && response.status < 400)) {
    throw new ApiError(SIGN_IN_EXPIRED, 401);
  }
  if (!response.ok) {
    let detail = response.statusText || `Request failed (${response.status})`;
    let hasDetail = false;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
        hasDetail = true;
      }
    } catch {
      // Error body wasn't JSON; keep statusText.
    }
    // Vercel's protection answers some requests (a JSON POST) with a 401 whose
    // JSON is {"error": {"message": "Protected deployment"}, ...} instead of a
    // redirect. The API's own 401 always carries `detail` and means something
    // else (a misconfigured key), so a 401 WITHOUT one is the sign-in wall.
    if (response.status === 401 && !hasDetail) {
      throw new ApiError(SIGN_IN_EXPIRED, 401);
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function uploadDocument(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return request<UploadResponse>("/documents", { method: "POST", body: formData });
}

/** `provider` selects which model answers. Omitted means the server default.
 *  Only the NAME crosses the wire — both API keys stay server-side. */
export function askQuestion(
  sessionId: string,
  question: string,
  provider?: LlmProvider,
  topK?: number,
): Promise<ChatResponse> {
  return request<ChatResponse>("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      question,
      provider: provider ?? null,
      top_k: topK ?? null,
    }),
  });
}

/** The session's document and its stored conversation, oldest turn first. */
export function getSessionHistory(sessionId: string): Promise<SessionHistoryResponse> {
  return request<SessionHistoryResponse>(`/sessions/${sessionId}/turns`);
}

/** A NEW session on the same document. The current session and its history are kept. */
export function startNewConversation(sessionId: string): Promise<NewConversationResponse> {
  return request<NewConversationResponse>(`/sessions/${sessionId}/new-conversation`, { method: "POST" });
}

export function resetConversation(sessionId: string): Promise<{ status: string }> {
  return request<{ status: string }>(`/sessions/${sessionId}/reset`, { method: "POST" });
}

export function deleteSession(sessionId: string): Promise<{ status: string }> {
  return request<{ status: string }>(`/sessions/${sessionId}`, { method: "DELETE" });
}

/** Stored chunks plus a short preview of each embedding. */
export function getChunks(sessionId: string): Promise<ChunksResponse> {
  return request<ChunksResponse>(`/documents/${sessionId}/chunks`);
}

/** Every value for one chunk (384, 768 or 1536 by provider) — requested only when a reader expands it. */
export function getChunkEmbedding(sessionId: string, chunkId: number): Promise<ChunkEmbedding> {
  return request<ChunkEmbedding>(`/documents/${sessionId}/chunks/${chunkId}/embedding`);
}
