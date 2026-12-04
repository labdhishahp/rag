"""Typo tolerance: correct towards the document's words, never past the evidence gate."""

import os
import sys
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "backend", "src"))

from rag import RAGSystem  # noqa: E402
from retriever import Retriever  # noqa: E402
from spelling import correct_query, document_vocabulary, edit_distance  # noqa: E402
from vector_store import VectorStore  # noqa: E402

TEXT = "The problem statement is to build an assistant that answers questions about a codebase."


def test_edit_distance_counts_a_swap_as_one_edit():
    assert edit_distance("statemnet", "statement", 2) == 1
    assert edit_distance("problme", "problem", 1) == 1
    assert edit_distance("abc", "xyz", 1) == 2            # stops past the limit


def test_corrects_only_towards_document_words():
    vocab = document_vocabulary([TEXT])
    assert correct_query("what was the problem statemnet", vocab) == "what was the problem statement"
    assert correct_query("What was the Problme statement", vocab) == "What was the Problem statement"
    # Correctly spelled, or nothing in the document within one keystroke: untouched.
    assert correct_query("what was the problem statement", vocab) is None
    assert correct_query("What is the capital of France?", vocab) is None
    # Short words are never touched ("teh" could be many things).
    assert correct_query("teh", vocab) is None


def test_ambiguous_correction_is_not_guessed():
    vocab = document_vocabulary(["cart card"])             # "carx" is one edit from both, equally common
    assert correct_query("carx", vocab) is None


# ---- through the answer pipeline, with a deterministic bag-of-words embedding ----

class BagOfWords:
    """Similarity = shared words, so a misspelled word genuinely stops matching."""
    name = "bow"
    dimension = 256
    hard_floor = 0.5
    soft_floor = 0.6

    def _vector(self, text):
        v = np.zeros(self.dimension, dtype=np.float32)
        for word in document_vocabulary([text]):
            v[zlib.crc32(word.encode()) % self.dimension] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_texts(self, texts):
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text):
        return self._vector(text)


class CountingLLM:
    name = "stub"
    active_model = "stub"

    def __init__(self):
        self.calls = 0

    def answer_with_context(self, *args, **kwargs):
        self.calls += 1
        return "An assistant for codebases [S1]."


def _rag():
    model = BagOfWords()
    store = VectorStore(model.dimension)
    chunks = [{"chunk_id": 0, "document_id": "d", "text": "problem statement", "page_number": 1,
               "page_label": "page", "section": None, "prev_chunk_id": None, "next_chunk_id": None,
               "char_start": 0, "char_end": 17}]
    store.add(model.embed_texts([c["text"] for c in chunks]), chunks)
    llm = CountingLLM()
    return RAGSystem(Retriever(model, store), llm, debug=False), llm


def test_typo_question_is_answered_after_correction():
    rag, llm = _rag()
    result = rag.answer("problem statemnet")
    assert not result["refused"] and llm.calls == 1
    assert result["corrected_query"] == "problem statement"
    assert result["retrieval_query"] == "problem statement"
    assert result["question"] == "problem statemnet"           # the model answers what was asked


def test_off_topic_question_is_still_refused_without_the_llm():
    rag, llm = _rag()
    result = rag.answer("capital of France")
    assert result["refused"] and llm.calls == 0
    assert result["corrected_query"] is None


def test_correct_question_needs_no_correction():
    rag, _ = _rag()
    assert rag.answer("problem statement")["corrected_query"] is None


def test_a_correction_that_still_finds_nothing_is_discarded():
    rag, llm = _rag()
    # "problme" corrects to "problem", but "problem" alone does not clear the floor here.
    result = rag.answer("problme capital france")
    assert result["refused"] and llm.calls == 0
    assert result["corrected_query"] is None
    assert result["retrieval_query"] == "problme capital france"
