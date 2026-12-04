"""Ask a question of an indexed document: retrieve, gate, generate, cite."""

import logging
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..config import settings
from ..rag_bridge import (
    EmbeddingError,
    LLMError,
    RAGSystem,
    compare_task,
    public_document_metadata,
    route_task,
    serialize_answer_result,
    summarize_task,
)
from ..security import AUTH, QUESTION_LIMIT, SESSION_LIMIT

logger = logging.getLogger("rag_api")
router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str
    question: str
    # Which model answers. Literal gives allowlist validation for free: an
    # unknown name is a 422 from Pydantic before any client is constructed.
    # None means "use the server default" (LLM_PROVIDER).
    provider: Optional[Literal["openai", "gemini"]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


@router.post("/api/chat", dependencies=[AUTH, QUESTION_LIMIT])
def chat(payload: ChatRequest, request: Request):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    state = request.app.state.rag_state
    try:
        session = state.load_session(payload.session_id)
    except EmbeddingError as exc:
        raise _embedding_unavailable(payload.session_id, exc) from exc
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found or expired. Upload a document to start a new one.",
        )

    # The user's choice is honoured exactly, or refused by name. Falling back to
    # the other provider would answer with a model they did not choose and label
    # the answer with it.
    provider = payload.provider or settings.llm_provider
    try:
        llm = state.llm_for(provider)
    except Exception as exc:  # noqa: BLE001 - missing key / SDK, not a crash
        logger.warning("LLM provider %r unavailable: %s", provider, exc)
        raise HTTPException(
            status_code=503,
            detail=f"The '{provider}' provider is not available on this server.",
        ) from exc

    rag = RAGSystem(
        retriever=session.retriever,
        llm=llm,
        top_k=payload.top_k,
        embedding_dimension=session.metadata.get("embedding_dimension"),
        debug=False,
        document_title=session.metadata.get("document_title"),
    )

    # WHICH TASK, decided from the text alone and completely independent of
    # which provider was chosen above. Every branch below returns the same
    # result shape and reuses the same context, citation and verification code
    # — there is one pipeline, with three ways of choosing evidence.
    task = route_task(question)
    dims = session.metadata.get("embedding_dimension")
    try:
        # Every task sees the conversation, so "summarize it in 3 bullets" or
        # "compare it with simple interest" can refer back to earlier turns.
        if task.kind == "summarize":
            result = summarize_task(session.retriever, llm, question, embedding_dimension=dims,
                                    conversation=session.conversation)
        elif task.kind == "compare":
            result = compare_task(session.retriever, llm, question,
                                  task.parts[0], task.parts[1], embedding_dimension=dims,
                                  conversation=session.conversation)
        else:
            result = rag.answer(question, session.conversation)
    except EmbeddingError as exc:
        # Before ValueError: the question has to be embedded by the provider
        # that indexed this document, and when that provider is down (an
        # exhausted credit balance, a revoked key) no other one may stand in.
        raise _embedding_unavailable(payload.session_id, exc,
                                     session.metadata.get("embedding_provider")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception:
        logger.exception("RAG answer failed for session %s", payload.session_id)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while generating the answer. See server logs for details.",
        ) from None

    RAGSystem.record_turn(session.conversation, result)
    # Persist only after a successful answer, so a failed turn never leaves a
    # half-written history for the next request to read back.
    state.save_turn(session)
    return serialize_answer_result(result)


def _embedding_unavailable(session_id: str, exc: Exception,
                           provider: Optional[str] = None) -> HTTPException:
    """
    A 503 naming the provider the document is tied to.

    The provider's own message goes to the log only: it is upstream text, and
    the user needs to know which provider to restore, not the raw response.
    """
    logger.error("Query embedding failed for session %s (provider=%s): %s",
                 session_id, provider, exc)
    name = f"the '{provider}'" if provider else "an"
    return HTTPException(
        status_code=503,
        detail=(
            f"This document was indexed with {name} embedding provider, which is "
            "unavailable right now, so the question cannot be searched. Another provider "
            "cannot be substituted for an existing document. Try again later, or upload "
            "the document again to index it with a provider that is available."
        ),
    )


@router.get("/api/sessions/{session_id}/turns", dependencies=[AUTH])
def get_history(session_id: str, request: Request):
    """
    A session's document and its stored conversation, oldest turn first.

    What lets the frontend reopen a session after a reload. Read straight from
    storage WITHOUT hydrating the retriever: showing history needs no vectors
    and no embedding provider, so it still works when a provider is down.
    """
    storage = request.app.state.rag_state.storage
    document_id = storage.touch_session(session_id)
    metadata = storage.get_document(document_id) if document_id else None
    if metadata is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    conversation = storage.load_conversation(session_id)
    return {
        "session_id": session_id,
        "document": public_document_metadata(metadata),
        "turns": [
            {
                "role": turn.role,
                "content": turn.content,
                "sources": turn.sources,
                "retrieval_query": turn.retrieval_query,
            }
            for turn in conversation.turns
        ],
    }


@router.post("/api/sessions/{session_id}/new-conversation", dependencies=[AUTH, SESSION_LIMIT])
def new_conversation(session_id: str, request: Request):
    """
    Start a fresh conversation on the same document, as a NEW session.

    The current session -- and its history -- is left exactly as it is, so it
    can still be reopened. (The reset endpoint below erases a session's turns
    instead; the UI no longer uses it for "New conversation".) Keyed by the
    current session id rather than a document id: only someone already holding
    a session on this document can branch from it.
    """
    storage = request.app.state.rag_state.storage
    document_id = storage.touch_session(session_id)
    metadata = storage.get_document(document_id) if document_id else None
    if metadata is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    return {
        "session_id": storage.create_session(document_id),
        "document": public_document_metadata(metadata),
    }


@router.post("/api/sessions/{session_id}/reset", dependencies=[AUTH])
def reset_session(session_id: str, request: Request):
    state = request.app.state.rag_state
    if not state.storage.clear_conversation(session_id):
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    return {"status": "ok"}


@router.delete("/api/sessions/{session_id}", dependencies=[AUTH])
def delete_session(session_id: str, request: Request):
    state = request.app.state.rag_state
    if not state.storage.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "ok"}
