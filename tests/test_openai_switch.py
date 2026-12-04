"""
Integration tests for the OpenAI switch: real app, real providers, in-memory storage.

    .venv/bin/python -m pytest -q tests/test_openai_switch.py

Needs OPENAI_API_KEY (and GEMINI_API_KEY / HF_TOKEN for the provider-health
checks). Makes a small number of live OpenAI calls (well under $0.05 a run);
never touches DATABASE_URL -- storage is forced in-memory below.
"""
import os
import sys

REPO = os.environ.get("REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["DATABASE_URL"] = ""                     # MemoryStorage: production DB untouched
os.environ.pop("VERCEL", None)
os.environ.pop("EMBEDDING_PROVIDER", None)          # exercise the code DEFAULT (openai)
os.environ.pop("LLM_PROVIDER", None)
os.environ["RATE_LIMIT_QUESTIONS"] = "0"
os.environ["RATE_LIMIT_UPLOADS"] = "0"
sys.path.insert(0, os.path.join(REPO, "backend"))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from api.routers import health as health_module  # noqa: E402
import embeddings  # noqa: E402  (src/, on the path via rag_bridge)

POLICY = (b"Acme Shipping Policy\n\nStandard shipping takes 5 to 7 business days after the "
          b"order is dispatched.\nExpress shipping costs $25 and arrives in 2 business days.\n"
          b"Returns are accepted within 30 days of delivery if the item is unused.\n")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def pdf_session(client):
    with open(os.path.join(REPO, "data/sample.pdf"), "rb") as f:
        r = client.post("/api/documents", files={"file": ("sample.pdf", f, "application/pdf")})
    assert r.status_code == 200, r.text
    return r.json()


def ask(client, sid, q, provider=None):
    r = client.post("/api/chat", json={"session_id": sid, "question": q, "provider": provider})
    return r.status_code, r.json()


# ---------------------------------------------------------------- health
def test_health_reports_live_provider_state(client):
    health_module._probe_cache.clear()
    h = client.get("/health").json()
    assert h["embedding_primary"] == "openai" and h["llm_default"] == "openai"
    assert h["embedding_providers"]["openai"]["available"] is True
    assert h["llm_providers"]["openai"]["available"] is True
    # HF has a valid token but no credits: configured, NOT available, reason given.
    hf = h["embedding_providers"]["huggingface"]
    assert hf["configured"] is True and hf["available"] is False and "402" in hf["error"]
    assert h["status"] == "ok"


def test_health_degrades_when_primary_fails(client, monkeypatch):
    health_module._probe_cache.clear()
    state = app.state.rag_state
    def broken():
        raise embeddings.EmbeddingError("The OpenAI account has no remaining credits (insufficient_quota).")
    monkeypatch.setattr(state.provider("openai"), "probe", broken)
    h = client.get("/health").json()
    assert h["status"] == "degraded"
    assert "insufficient_quota" in h["embedding_providers"]["openai"]["error"]
    health_module._probe_cache.clear()


def test_insufficient_quota_is_not_reported_as_rate_limit(monkeypatch):
    model = embeddings.create_provider("openai")
    resp = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
    err = openai.RateLimitError("quota", response=resp, body={"code": "insufficient_quota"})
    monkeypatch.setattr(model._client.embeddings, "create", lambda **kw: (_ for _ in ()).throw(err))
    with pytest.raises(embeddings.EmbeddingError, match="no remaining credits"):
        model.embed_texts(["x"])


# ---------------------------------------------------------------- uploads
def test_pdf_upload_indexes_with_openai_title_format(pdf_session):
    doc = pdf_session["document"]
    assert (doc["embedding_provider"], doc["embedding_model"], doc["embedding_dimension"]) == \
        ("openai", "text-embedding-3-small", 1536)
    assert doc["embedding_input_format"] == "title-v1"
    assert doc["document_title"] == "Acme Corporation · Annual Report 2024 (Overview)"


def test_text_upload_and_answer(client):
    r = client.post("/api/documents", files={"file": ("shipping_policy.txt", POLICY, "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["document"]["document_title"] == "shipping policy"
    s, a = ask(client, r.json()["session_id"], "How much does express shipping cost?")
    assert s == 200 and "$25" in a["answer"] and not a["refused"]


def test_empty_and_unsupported_uploads_rejected(client):
    assert client.post("/api/documents", files={"file": ("e.pdf", b"", "application/pdf")}).status_code == 400
    assert client.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400


# ---------------------------------------------------------------- retrieval + answers
def test_subject_named_question_now_answered(client, pdf_session):
    s, a = ask(client, pdf_session["session_id"], "What was Acme's total revenue in 2024?")
    assert s == 200 and "127.4" in a["answer"] and a["cited_labels"], a["answer"]
    assert a["llm_provider"] == "openai"


def test_follow_up_uses_history(client, pdf_session):
    sid = pdf_session["session_id"]
    s1, _ = ask(client, sid, "Who is the Chief Technology Officer?")
    s2, a = ask(client, sid, "When did they join?")
    assert s1 == s2 == 200 and a["was_follow_up"]
    assert "Okonkwo" in a["retrieval_query"] or "Chief Technology Officer" in a["retrieval_query"]


@pytest.mark.parametrize("q,expect_gate", [
    ("What is the capital of France?", True),      # off-topic: the similarity gate, no LLM call
    ("What is Acme's dividend policy?", False),    # topical but absent: the LLM's grounded refusal
])
def test_unsupported_questions_refused(client, pdf_session, q, expect_gate):
    s, a = ask(client, pdf_session["session_id"], q)
    assert s == 200 and a["refused"], a["answer"]
    assert (not a["llm_called"]) == expect_gate


def test_gemini_generation_still_selectable(client, pdf_session):
    s, a = ask(client, pdf_session["session_id"], "Who is the Chief Technology Officer?", provider="gemini")
    assert s == 200 and a["llm_provider"] == "gemini"


# ---------------------------------------------------------------- cross-provider safety
def _fake_doc(doc_id, provider, dim, fmt="plain"):
    state = app.state.rag_state
    chunks = [{"chunk_id": 0, "text": "x", "page_number": 1, "page_label": "page",
               "prev_chunk_id": None, "next_chunk_id": None, "document_name": doc_id}]
    state.storage.save_document({"document_id": doc_id, "embedding_provider": provider,
                                 "embedding_dimension": dim, "embedding_input_format": fmt,
                                 "filename": doc_id}, chunks, np.random.rand(1, dim).astype(np.float32))
    return state.storage.create_session(doc_id)


def test_hf_document_is_never_queried_with_openai(client):
    s, a = ask(client, _fake_doc("hf-doc", "huggingface", 384), "What is x?")
    assert s == 503 and "'huggingface'" in a["detail"]


def test_dimension_mismatch_refused(client):
    s, a = ask(client, _fake_doc("bad-dim", "gemini", 1536), "What is x?")
    assert s == 503


def test_gemini_document_routed_to_gemini_not_openai():
    # Routing is decided from the stored record; no Gemini call is needed to
    # prove it (and Gemini's free quota may be spent). The query vector for this
    # document can only ever come from the provider that built its vectors.
    sid = _fake_doc("gem-doc", "gemini", 768)
    session = app.state.rag_state.load_session(sid)
    assert session.retriever.embedding_model.name == "gemini"
    assert session.retriever.embedding_model.dimension == 768
    assert session.retriever.vector_store._vectors.shape[1] == 768


def test_reupload_replaces_all_chunks_consistently(client):
    # A document recorded as Gemini-768 is re-uploaded: every chunk is replaced
    # with OpenAI-1536 under the SAME document id -- never a mixture.
    from api.rag_bridge import index_document_from_upload  # noqa: F401  (path setup)
    from pipeline import make_document_id
    doc_id = make_document_id(POLICY)
    _fake_doc(doc_id, "gemini", 768)
    r = client.post("/api/documents", files={"file": ("policy.txt", POLICY, "text/plain")})
    assert r.json()["document"]["document_id"] == doc_id
    chunks, vectors = app.state.rag_state.storage.load_chunks(doc_id)
    assert vectors.shape == (len(chunks), 1536)
    assert app.state.rag_state.storage.get_document(doc_id)["embedding_provider"] == "openai"


# ---------------------------------------------------------------- no Anthropic anywhere
def test_anthropic_not_a_provider(client):
    from llm import LLM_PROVIDERS, LLMError, create_llm  # noqa: F401
    assert "anthropic" not in LLM_PROVIDERS and set(LLM_PROVIDERS) == {"openai", "gemini"}
    with pytest.raises(Exception):
        create_llm("anthropic")
    h = client.get("/health").json()
    assert set(h["llm_providers"]) == {"openai", "gemini"}
    assert h["llm_default"] == "openai"


def test_anthropic_rejected_by_request_validation(client, pdf_session):
    r = client.post("/api/chat", json={"session_id": pdf_session["session_id"], "question": "hi",
                                       "provider": "anthropic"})
    assert r.status_code == 422


def test_anthropic_package_not_needed():
    import importlib.util
    assert importlib.util.find_spec("anthropic") is None  # app imported and ran without it


def test_no_anthropic_references_in_source():
    import pathlib
    import re
    root = pathlib.Path(REPO)
    skip = {"node_modules", ".venv", ".git", ".next", "__pycache__", "results"}
    hits = []
    for path in root.rglob("*"):
        # This file names "anthropic" in order to assert its absence elsewhere.
        if path.is_dir() or skip & set(path.parts) or path.name in (".env", ".env.local") \
                or path.resolve() == pathlib.Path(__file__).resolve():
            continue
        if path.suffix not in {".py", ".ts", ".tsx", ".js", ".mjs", ".json", ".txt", ".toml", ".md", ".example", ".jsonl"} \
                and path.name != ".env.example":
            continue
        text = path.read_text(errors="ignore")
        if re.search(r"anthropic|claude-|ANTHROPIC_API_KEY", text, re.I):
            hits.append(str(path.relative_to(root)))
    assert hits == [], hits


# ---------------------------------------------------------------- resume regression
# Production bug (2026-10-23): on an uploaded resume, "what is candidates name?",
# "what her email?" and "whats her education?" were all refused by the evidence
# gate (best similarity 0.27-0.30 < floor 0.30) although the chunk holding all
# three was retrieved. Chunks are embedded under the document title (the
# person's name); a query saying "her" carries none of it. Fixed by resolving
# subject references to the document title for retrieval (resolve_subject).
sys.path.insert(0, os.path.join(REPO, "tests", "fixtures"))
from make_resume import DEGREE, EMAIL, INSTITUTION, NAME, resume_pdf_bytes  # noqa: E402


def _resume_session(client):
    r = client.post("/api/documents", files={"file": ("fictional_resume.pdf", resume_pdf_bytes(), "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["document"]["document_title"] == NAME
    return r.json()["session_id"]


def test_resume_questions_as_typed_in_production(client):
    sid = _resume_session(client)
    s, a = ask(client, sid, "what is candidates name?")
    assert s == 200 and not a["refused"] and NAME in a["answer"], a["answer"]
    assert a["was_follow_up"] is False          # resolving "candidate" is not a follow-up
    s, a = ask(client, sid, "what her email?")
    assert s == 200 and not a["refused"] and EMAIL in a["answer"], a["answer"]
    s, a = ask(client, sid, "whats her education?")
    assert s == 200 and not a["refused"], a["answer"]
    assert "Northfield" in a["answer"] or "Computer Engineering" in a["answer"], a["answer"]


@pytest.mark.parametrize("q,expected", [
    ("What is the candidate's name?", NAME),
    ("What is her email?", EMAIL),
    ("What is her education?", "Computer Engineering"),
])
def test_resume_questions_standalone(client, q, expected):
    s, a = ask(client, _resume_session(client), q)
    assert s == 200 and not a["refused"] and expected in a["answer"], a["answer"]
    assert a["best_similarity"] >= 0.45     # clear of BOTH floors, not scraping past them


def test_resume_unsupported_subject_question_refused_by_model(client):
    s, a = ask(client, _resume_session(client), "What is her expected salary?")
    assert s == 200 and a["refused"] and a["llm_called"], a["answer"]


def test_resume_off_topic_still_refused_by_gate(client):
    s, a = ask(client, _resume_session(client), "What is the capital of France?")
    assert s == 200 and a["refused"] and not a["llm_called"]


def test_resolve_subject_is_narrow():
    from query_understanding import resolve_subject
    assert resolve_subject("what her email?", "Jane Doe") == "what her email? (Jane Doe)"
    assert resolve_subject("what is candidates name?", "Jane Doe").endswith("(Jane Doe)")
    for unchanged in ("What is the capital of France?", "What was Acme's revenue?",
                      "What are their products?", "Is there a deposit for it?",
                      "What is the history of the company?", "Where does Jane Doe live?"):
        assert resolve_subject(unchanged, "Jane Doe") == unchanged
    assert resolve_subject("what her email?", None) == "what her email?"


def test_openai_floors_unchanged():
    from config import FLOORS_BY_PROVIDER
    assert FLOORS_BY_PROVIDER["openai"] == (0.30, 0.45)


# ---------------------------------------------------------------- sessions, history, follow-ups
FORMULA_PDF = os.path.join(REPO, "data", "formula_sample.pdf")


def _upload(client, name, data, mime):
    r = client.post("/api/documents", files={"file": (name, data, mime)})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _formula_session(client):
    with open(FORMULA_PDF, "rb") as f:
        return _upload(client, "formula_sample.pdf", f.read(), "application/pdf")


def test_history_endpoint_returns_document_and_turns_in_order(client):
    sid = _upload(client, "policy.txt", POLICY, "text/plain")
    ask(client, sid, "How much does express shipping cost?")
    ask(client, sid, "How long does it take?")
    r = client.get(f"/api/sessions/{sid}/turns")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid and body["document"]["filename"] == "policy.txt"
    assert "chunks" not in body["document"] and "embeddings" not in body["document"]
    assert [t["role"] for t in body["turns"]] == ["user", "assistant", "user", "assistant"]
    assert body["turns"][0]["content"] == "How much does express shipping cost?"
    assert "$25" in body["turns"][1]["content"]
    assert body["turns"][3]["sources"], "assistant turns keep their sources"


def test_history_unknown_session_is_404(client):
    assert client.get("/api/sessions/does-not-exist/turns").status_code == 404


def test_previous_session_survives_a_new_upload(client):
    first = _upload(client, "policy.txt", POLICY, "text/plain")
    ask(client, first, "How much does express shipping cost?")
    _upload(client, "fictional_resume.pdf", resume_pdf_bytes(), "application/pdf")   # a second document
    history = client.get(f"/api/sessions/{first}/turns").json()
    assert len(history["turns"]) == 2
    s, a = ask(client, first, "And how long does standard shipping take?")       # still usable
    assert s == 200 and not a["refused"]


def test_frontend_no_longer_deletes_the_previous_session_on_upload():
    import re
    src = open(os.path.join(REPO, "frontend", "components", "KnowledgeAssistant.tsx")).read()
    handle_indexed = re.search(r"function handleIndexed\(.*?\n  }\n", src, re.S).group(0)
    assert "deleteSession" not in handle_indexed


def test_bare_explain_in_detail_is_a_follow_up(client):
    sid = _formula_session(client)
    ask(client, sid, "What is the present value formula?")
    s, a = ask(client, sid, "explain in detail")
    assert s == 200 and a["was_follow_up"] and a["depth"] == "detailed"
    assert "present value formula" in a["retrieval_query"].lower()
    assert not a["refused"] and "PV" in a["answer"], a["answer"][:200]


def test_compare_resolves_a_pronoun_from_the_previous_question(client):
    sid = _formula_session(client)
    ask(client, sid, "What is compound interest?")
    s, a = ask(client, sid, "compare it with simple interest")
    assert s == 200 and a["task"] == "compare" and not a["refused"], a["answer"][:200]
    # Both sides found evidence: the answer cites A-labels (compound interest,
    # resolved from "it") and B-labels (simple interest).
    assert "[A" in a["answer"] and "[B" in a["answer"], a["answer"][:300]


def test_summarize_and_compare_prompts_carry_the_conversation():
    from conversation import Conversation
    from tasks import compare, summarize
    from api.rag_bridge import index_document_from_upload
    with open(FORMULA_PDF, "rb") as f:
        retriever, _ = index_document_from_upload(f.read(), "formula_sample.pdf",
                                                  embedding_model=embeddings.create_provider("openai"))

    class Spy:
        model = active_model = "spy"
        prompts: list = []
        def generate(self, prompt):
            self.prompts.append(prompt)
            return "ok [S1]"

    conv = Conversation()
    conv.add_user("What is compound interest?")
    conv.add_assistant("Interest on principal plus accumulated interest [S1].")
    spy = Spy()
    summarize(retriever, spy, "summarize it in 3 bullets", conversation=conv)
    summarize(retriever, spy, "summarize the document")
    compare(retriever, spy, "compare it with simple interest", "it", "simple interest", conversation=conv)
    with_conv, without_conv, compare_prompt = spy.prompts
    assert "CONVERSATION SO FAR" in with_conv and "What is compound interest?" in with_conv
    assert "CONVERSATION SO FAR" not in without_conv
    assert "CONVERSATION SO FAR" in compare_prompt
    # "it" was searched as the previous question and is named by its topic.
    assert "**compound interest**" in compare_prompt


@pytest.mark.parametrize("q,expected", [
    ("explain in detail", True), ("Explain in more detail please", True), ("more details", True),
    ("go deeper", True), ("continue", True),
    ("explain compound interest in detail", False), ("What are the details of the refund policy?", False),
    ("What is compound interest?", False),
])
def test_bare_requests_need_context(q, expected):
    from query_understanding import understand
    assert understand(q).needs_context is expected


@pytest.mark.parametrize("q,parts", [
    ("compare it with simple interest", ["it", "simple interest"]),
    ("how does that differ from the 2023 figure?", ["that", "2023 figure"]),
    ("compare the latter with simple interest", ["latter", "simple interest"]),
    ("compare simple and compound interest", ["simple interest", "compound interest"]),   # unchanged
])
def test_compare_routing_keeps_pronoun_subjects(q, parts):
    from task_router import route
    t = route(q)
    assert t.kind == "compare" and t.parts == parts


def test_upload_logs_contain_no_document_text(capsys):
    from api.rag_bridge import index_document_from_upload
    index_document_from_upload(POLICY, "Jane_Doe_policy.txt", embedding_model=embeddings.create_provider("openai"))
    out = capsys.readouterr().out
    assert "=== CHUNKING ===" in out                      # structure is still logged
    for leaked in ("Express shipping", "Standard shipping", "Returns are accepted", "Jane_Doe"):
        assert leaked not in out, leaked


# ---------------------------------------------------------------- new conversation / forget
def _function_source(src, name):
    import re
    return re.search(rf"(async )?function {name}\(.*?\n  }}\n", src, re.S).group(0)


def test_new_conversation_creates_a_fresh_session_and_keeps_the_old_one(client):
    old = _upload(client, "policy.txt", POLICY, "text/plain")
    ask(client, old, "How much does express shipping cost?")
    r = client.post(f"/api/sessions/{old}/new-conversation")
    assert r.status_code == 200
    new = r.json()["session_id"]
    assert new != old and r.json()["document"]["filename"] == "policy.txt"
    assert "chunks" not in r.json()["document"] and "embeddings" not in r.json()["document"]

    # The old conversation is untouched and still reopenable / answerable.
    assert len(client.get(f"/api/sessions/{old}/turns").json()["turns"]) == 2
    # The new one starts empty, on the same document, and answers.
    assert client.get(f"/api/sessions/{new}/turns").json()["turns"] == []
    s, a = ask(client, new, "How long does standard shipping take?")
    assert s == 200 and not a["refused"] and not a["was_follow_up"]
    # Asking in the new session does not add to the old one.
    assert len(client.get(f"/api/sessions/{old}/turns").json()["turns"]) == 2
    assert len(client.get(f"/api/sessions/{new}/turns").json()["turns"]) == 2


def test_new_conversation_unknown_session_is_404(client):
    assert client.post("/api/sessions/does-not-exist/new-conversation").status_code == 404


def test_new_conversation_is_rate_limited(client, monkeypatch):
    from api.config import settings
    sid = _upload(client, "policy.txt", POLICY, "text/plain")
    monkeypatch.setattr(settings, "rate_limit_sessions", 2)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 3600)
    headers = {"x-client-id": "rate-limit-test-client"}
    codes = [client.post(f"/api/sessions/{sid}/new-conversation", headers=headers).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_frontend_new_conversation_does_not_erase_history():
    src = open(os.path.join(REPO, "frontend", "components", "KnowledgeAssistant.tsx")).read()
    body = _function_source(src, "handleNewConversation")
    assert "startNewConversation" in body and "resetConversation" not in body
    assert "resetConversation" not in src          # no remaining caller of the erase endpoint


def test_frontend_forget_is_local_only_and_confirmed():
    src = open(os.path.join(REPO, "frontend", "components", "KnowledgeAssistant.tsx")).read()
    body = _function_source(src, "handleForgetSessions")
    assert "window.confirm" in body
    for server_call in ("deleteSession", "resetConversation", "startNewConversation",
                        "getSessionHistory", "askQuestion", "fetch(", "request("):
        assert server_call not in body, server_call
    assert "RECENT_SESSIONS_KEY" in body and "ACTIVE_SESSION_KEY" in body
