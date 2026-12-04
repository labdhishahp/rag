"""
Index an uploaded document: the whole ingestion half of the pipeline.

    file bytes -> extract -> chunk -> embed -> vector store -> Retriever

Input:  file bytes + filename (PDF or DOCX)
Output: a Retriever ready to search, plus document metadata for the UI
"""

import hashlib
from typing import Callable, Optional

import fitz

from chunker import chunk_pages
from document_loader import extract_title, load_document_from_bytes
from embeddings import FALLBACK_PROVIDER, EmbeddingModel, create_provider
from retriever import Retriever
from vector_store import VectorStore

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


class DocumentProcessingError(Exception):
    """Raised when document ingestion or indexing fails."""


def make_document_id(file_bytes: bytes) -> str:
    """
    A short, stable identifier for a document, derived from its CONTENT.

    Why content and not the filename:
      The same file renamed is still the same document and should keep its ID.
      Two different files that happen to share a name must not collide. Hashing
      the bytes gives us both properties for free.

    12 hex characters is 48 bits — ample for the handful of documents this app
    holds, and short enough to read in debug output.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:12]


def embedding_inputs(chunks: list[dict], embedding_model, title: str) -> list[str]:
    """
    The exact strings a provider embeds for these chunks.

    One function for the pipeline AND the eval harness, so the harness measures
    what production indexes rather than a copy that can drift from it.

    "plain" (huggingface, gemini): the chunk text, unchanged.

    "title-v1" (openai): the chunk under its document's title,

        <document title>
        <chunk text>

    Measured, not assumed. text-embedding-3-small ranked "Total revenue for
    fiscal year 2024 was $127.4 million" 7th of 12 for "What was Acme's total
    revenue in 2024?", because that chunk never says "Acme" and five others
    do. The same question without "Acme" ranked it 1st (0.724), and the same
    chunk with the title prepended scored 0.797 against the original question.
    The header puts the document's subject back into chunks that depend on it.

    Title only, and that was measured too (eval/dev.jsonl, never the test
    set): adding the section heading as a second line LOWERED recall@3 on
    long documents (0.79 -> 0.75), while title alone raised it to 0.83 and
    answerable coverage from 0.83 to 0.88. Hybrid BM25 fusion on top added
    nothing, so it was not kept.

    Only the EMBEDDED string changes. chunk["text"] -- what is stored, cited
    and shown to the model -- is untouched, so no answer or citation changes
    except through which chunks are retrieved.
    """
    fmt = getattr(embedding_model, "input_format", "plain")
    if fmt == "plain":
        return [chunk["text"] for chunk in chunks]
    if fmt != "title-v1":
        raise ValueError(f"Unknown embedding input format {fmt!r}")
    if not title:
        return [chunk["text"] for chunk in chunks]
    return [f"{title}\n{chunk['text']}" for chunk in chunks]


def _document_metadata(
    pages: list[dict],
    retriever: Retriever,
    embedding_model: EmbeddingModel,
    filename: str,
    document_id: str | None = None,
    title: str = "",
) -> dict:
    return {
        "filename": filename,
        "document_id": document_id,
        "page_label": pages[0].get("page_label", "page") if pages else "page",
        "page_count": len(pages),
        "chunk_count": retriever.vector_store.ntotal,
        # Which embedding space this document's vectors live in. Recorded, not
        # inferred, because every later query MUST be embedded by the same
        # provider — see embeddings.py. Without this the fallback would be
        # unsafe: a document indexed by the fallback could be queried by the
        # primary, comparing 384-d vectors against 768-d ones.
        "embedding_provider": getattr(embedding_model, "name", None),
        "embedding_model": getattr(embedding_model, "model_name", None),
        "embedding_dimension": embedding_model.dimension,
        # What was embedded, alongside who embedded it: the same model given
        # differently built inputs produces vectors whose scores are not
        # comparable against one threshold. Re-indexing must reproduce both.
        "embedding_input_format": getattr(embedding_model, "input_format", "plain"),
        "document_title": title,
        "status": "ready",
    }


def index_document_from_upload(
    file_bytes: bytes,
    filename: str,
    embedding_model: Optional[EmbeddingModel] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    on_step: Optional[Callable[[str], None]] = None,
) -> tuple[Retriever, dict]:
    """
    Process an uploaded document once: extract → chunk → embed → index.

    on_step: optional callback for UI progress messages.
    Returns (retriever, metadata) for session storage.
    """

    def step(message: str) -> None:
        if on_step:
            on_step(message)

    if not file_bytes:
        raise DocumentProcessingError("The uploaded file is empty.")

    # ---------------------------------------------------------
    # STEP 1: EXTRACT TEXT
    # ---------------------------------------------------------
    step("Extracting text...")

    try:
        pages = load_document_from_bytes(file_bytes, filename)

    except ValueError as exc:
        raise DocumentProcessingError(str(exc)) from exc

    except fitz.FileDataError as exc:
        raise DocumentProcessingError(
            "Invalid PDF file. Please upload a valid PDF document."
        ) from exc

    except Exception as exc:
        raise DocumentProcessingError(
            "Failed to read the document. See terminal logs for details."
        ) from exc

    if embedding_model is None:
        embedding_model = EmbeddingModel()

    # ---------------------------------------------------------
    # STEP 2: CREATE CHUNKS
    # ---------------------------------------------------------
    step("Creating chunks...")

    document_id = make_document_id(file_bytes)

    try:
        chunks = chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            document_name=filename,
            document_id=document_id,
        )
    except ValueError as exc:
        raise DocumentProcessingError(str(exc)) from exc

    # Structure only -- never the text. This runs on every upload in
    # production, and stdout is the deployment's log: a 60-character preview
    # per chunk put uploaded resumes into the platform logs. The filename is
    # left out for the same reason (it often names a person); the document id
    # identifies the upload.
    print("\n=== CHUNKING ===")
    print(f"document id={document_id}")
    print(f"pages={len(pages)} chunks={len(chunks)} "
          f"size={chunk_size} overlap={chunk_overlap}")
    for chunk in chunks:
        print(f"  chunk {chunk['chunk_id']:>3} | {chunk['page_label']} "
              f"{chunk['page_number']:>2} | {len(chunk['text']):>4} chars")

    # ---------------------------------------------------------
    # STEP 3: GENERATE EMBEDDINGS
    # ---------------------------------------------------------
    step("Generating embeddings...")

    title = extract_title(file_bytes, filename)

    try:
        embeddings = embedding_model.embed_texts(embedding_inputs(chunks, embedding_model, title))

    except Exception as exc:
        # provider_for_indexing() falls back only when the primary cannot be
        # BUILT -- a missing key. A key that is present but rejected at call
        # time (expired, or out of inference credits) builds fine and fails
        # HERE instead, which is past that point, so the fallback never got a
        # turn. Retry it at the call that actually failed.
        #
        # Every text is re-embedded, never just the batch that failed: vectors
        # from two providers are two different coordinate systems, and a
        # document holding both would rank nonsense. STEP 4 sizes the store
        # from whichever model ends up here and STEP 5 records it, so queries
        # against this document use that same provider -- the index-time-only
        # fallback rule still holds.
        current = getattr(embedding_model, "name", None)
        if not FALLBACK_PROVIDER or FALLBACK_PROVIDER == current:
            raise DocumentProcessingError(
                "Failed to generate embeddings. See terminal logs for details."
            ) from exc

        print(f"\n=== EMBEDDINGS === provider {current!r} failed ({exc}); "
              f"re-embedding this document with {FALLBACK_PROVIDER!r}")
        try:
            embedding_model = create_provider(FALLBACK_PROVIDER)
            # Rebuilt for THIS provider: its input format may differ.
            embeddings = embedding_model.embed_texts(
                embedding_inputs(chunks, embedding_model, title)
            )
        except Exception as fallback_exc:
            raise DocumentProcessingError(
                "Failed to generate embeddings. See terminal logs for details."
            ) from fallback_exc

    # ---------------------------------------------------------
    # STEP 4: BUILD VECTOR SEARCH INDEX
    # ---------------------------------------------------------
    step("Building search index...")

    try:
        store = VectorStore(
            dimension=embedding_model.dimension
        )

        store.add(
            embeddings,
            chunks,
        )

        retriever = Retriever(
            embedding_model,
            store,
        )

    except Exception as exc:
        raise DocumentProcessingError(
            "Failed to build the search index. See terminal logs for details."
        ) from exc

    # ---------------------------------------------------------
    # STEP 5: CREATE DOCUMENT METADATA
    # ---------------------------------------------------------
    metadata = _document_metadata(
        pages,
        retriever,
        embedding_model,
        filename,
        document_id=document_id,
        title=title,
    )
    metadata["chunks"] = chunks
    metadata["embeddings"] = embeddings

    return retriever, metadata
