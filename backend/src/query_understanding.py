"""
Read the user's request BEFORE retrieving or generating.

Two questions, both answered deterministically:

  1. How much detail does the user want?         -> depth
       "What is the formula?"                        brief
       "Explain the formula."                        normal
       "Explain the formula in detail."              detailed
       "Give me an example."                         normal + wants_example

  2. Is the message a follow-up that leans on the conversation?  -> needs_context
       "Explain it in more detail."   "What about the previous one?"
       (Used from Phase 4 onward; defined here because both are properties of
        the same sentence and are read in the same place.)

Why deterministic:
  These are cheap lexical judgements. A word list gets ~90% of them right, is
  free, runs in microseconds, and — most importantly — you can read exactly why
  it decided what it decided. An LLM classifier would cost a call per question
  against a 5-request-per-minute quota and hide its reasoning. If evaluation
  shows the heuristics missing real cases, upgrade THEN, with the miss list as
  the evidence.

Why depth matters for RETRIEVAL, not just wording:
  "Give me just the equation" should retrieve less (no neighbours), and
  "explain in detail" should retrieve more (neighbours + a larger budget).
  Depth is the switch that turns the same retriever into two different
  retrievers. Making the LLM merely "talk more" would not add a single piece of
  evidence it did not already have.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- depth ---------------------------------------------------------------

_BRIEF_CUES = (
    r"\bjust\b", r"\bonly\b", r"\bbriefly\b", r"\bin short\b", r"\bone[- ]line\b",
    r"\bone sentence\b", r"\bquick(ly)?\b", r"\bshort answer\b", r"\btl;?dr\b",
    r"\bwhat is the (formula|equation|definition|value|name|number)\b",
    # Short singular factoid ("Who is the CEO?"). Plural "what are the ..." asks
    # for a list, which needs the normal depth to come back complete.
    r"^(what|who|when|where|which) (is|was) [^,]{1,40}\?$",
    # Quantity questions: "How long does standard shipping take?", "How much
    # does express cost?". These were falling through to `normal`, whose
    # instruction asks the model to add explanation — so a two-word answer came
    # back as a paragraph restating the question's own condition.
    #
    # The bound is measured, not guessed: the motivating question
    # "How long does standard shipping usually take after the order is
    # dispatched?" is 75 characters, leaving a 67-character tail after
    # "How long". A .{0,60} bound would silently not match it.
    #
    # [^?] rather than . so a multi-clause question cannot slip through on its
    # final "?" — "How long does X take, and how does Y work ... ?" stays normal.
    r"^how (long|much|many|often|far|old)\b[^?]{0,80}\?$",
    # "When does the order ship?", "What does the policy cover?" — a short
    # interrogative with an auxiliary verb. The middle word is optional so both
    # "when does" and "how long does" shapes are covered.
    #
    # This deliberately also matches "How does compounding work?", which is NOT
    # a factoid. It stays at normal depth anyway: understand() requires
    # `brief_hits and not explain_hits`, and _EXPLAIN_CUES already owns
    # "how does". The explain cue is the safety net, not this bound.
    r"^(what|who|when|where|which|how) (\w+ )?(does|do|did|is|are|was|were)\b[^?]{0,70}\?$",
)
_DETAILED_CUES = (
    r"\bin[- ]detail\b", r"\bdetailed\b", r"\bthoroughly\b", r"\bcomprehensive(ly)?\b",
    r"\bstep[- ]by[- ]step\b", r"\belaborate\b", r"\bexplain\b.*\b(how|why)\b",
    r"\bwalk me through\b", r"\bin depth\b", r"\beverything (about|on)\b",
    r"\bfull explanation\b", r"\bexplain (it|this|that)\b.*\b(more|further|fully)\b",
    # Asking for MORE detail than was given: "in more detail", "more details",
    # "go deeper", "explain further". ("the details of X" stays normal depth.)
    r"\bin (more|greater|further|full) detail\b", r"\bmore details?\b",
    r"\b(go|dig) deeper\b", r"\bexplain further\b",
)
_EXPLAIN_CUES = (
    r"\bexplain\b", r"\bhow does\b", r"\bhow do\b", r"\bwhy\b", r"\bdescribe\b",
    r"\bwhat does .* mean\b", r"\bhow (it|this|that) works\b", r"\bmechanism\b",
)
_EXAMPLE_CUES = (
    r"\bexample\b", r"\bfor instance\b", r"\bworked\b", r"\billustrat", r"\bshow me\b",
    r"\bsample calculation\b", r"\bwalk(ed)? example\b",
)

# --- follow-up detection (Phase 4) --------------------------------------

_REFERENT_CUES = (
    r"^\s*(and|also|but|so|then|what about|how about)\b",
    r"\b(it|its|this|that|these|those|they|them|he|she|him|her|his|the (previous|former|latter|second|first|other|same) one)\b",
    r"\b(more|further|again|elaborate|expand)\b",
    r"\b(the (previous|above|earlier|last) (one|answer|point|method|formula))\b",
    r"^\s*(why|how|when|where)\s*[.?!]*\s*$",
    r"\b(compare|difference) (it|that|this|them)\b",
    r"\bwhich (one|is better|would you)\b",
    # A request for an example with no topic named: "Can you give me an example?"
    #
    # The terminal-punctuation class is deliberate, not cosmetic. These two cues
    # used to end in `\??\s*$`, which accepts a question mark or nothing but NOT
    # a full stop — so "Give me an example?" was read as a follow-up and "Give
    # me an example." was not. The miss was invisible for a long time because
    # retrieval on the bare sentence happened to land near the right chunk
    # anyway; it only became a visible refusal once the scores shifted. A cue
    # about sentence MEANING should never hinge on which terminator was typed.
    r"^\s*(can you |could you |please |would you )?(give|show|provide)( me)? (an|another|one more|a second|some) examples?\s*[.?!]*\s*$",
    # A short definite reference with no topic: "What do the variables mean?"
    r"^\s*(what|how|why|when)\b.{0,30}\bthe (variables?|formula|equation|method|approach|steps?|process|policy|terms?|components?|parts?)\b",
)


@dataclass
class QueryUnderstanding:
    question: str
    depth: str                       # "brief" | "normal" | "detailed"
    wants_example: bool
    wants_explanation: bool
    needs_context: bool              # leans on prior turns (Phase 4)
    cues: list[str] = field(default_factory=list)   # which rules fired — for debug prints

    def describe(self) -> str:
        flags = []
        if self.wants_example:
            flags.append("example")
        if self.wants_explanation:
            flags.append("explanation")
        if self.needs_context:
            flags.append("follow-up")
        return f"{self.depth}" + (f" (+{', '.join(flags)})" if flags else "")


# A question that refers to the document's subject without naming it: "What
# is her email?", "what is candidates name?". Third-person singular pronouns
# and role nouns only -- "they"/"their"/"it" also refer to plain plural or
# inanimate nouns far too often to mean "the document's subject".
_SUBJECT_REFERENCE = re.compile(
    r"\b(she|her|hers|herself|he|him|his|himself"
    r"|(the|this) (candidate|applicant|author|person|individual)"
    r"|candidate'?s?|applicant'?s?)\b",
    re.IGNORECASE,
)


def resolve_subject(query: str, subject: str | None) -> str:
    """
    Append the document's subject to a query that refers to it implicitly.

    Retrieval only. Chunks of a title-v1 document are embedded under the
    document's title (pipeline.embedding_inputs), and for a resume that title
    IS the person. A query that says "her" carries none of that direction:
    on a production resume, "what her email?" scored 0.217 against the chunk
    holding the email -- below the 0.30 evidence floor, so it was refused
    without the model ever seeing the answer. With the subject appended it
    scores 0.590.

    Deliberately narrow: a query that names its subject, or has no subject
    reference, is returned unchanged -- so an off-topic question cannot be
    lifted over the evidence floor by this. A question about the subject that
    the document does not answer ("her expected salary") does now reach the
    model, which refuses it from the evidence; that is the second line of
    defence working as designed, not the gate failing.
    """
    if not subject or not _SUBJECT_REFERENCE.search(query) or subject.lower() in query.lower():
        return query
    return f"{query} ({subject})"


# A message made ONLY of request words names no topic: "explain in detail",
# "more details please", "go deeper", "continue". It cannot stand alone, so it
# leans on the conversation. Any content word ("explain compound interest in
# detail") makes it a standalone question again. The referent cues above miss
# these because they contain no pronoun: "explain in detail" used to be
# searched as the literal words "explain in detail".
_REQUEST_WORDS = frozenset(
    "explain explaining explanation elaborate expand describe detail details detailed more further "
    "deeper depth continue".split()
)
_FILLER_WORDS = frozenset(
    "in on a an the please pls can could would you me bit little lot go give tell provide with some "
    "about again fully thoroughly step by keep going now and ok okay thanks i want need".split()
)


def _is_bare_request(low: str) -> bool:
    words = re.findall(r"[a-z']+", low)
    return (
        bool(words)
        and any(w in _REQUEST_WORDS for w in words)
        and all(w in _REQUEST_WORDS or w in _FILLER_WORDS for w in words)
    )


def _any(patterns, text: str) -> list[str]:
    return [p for p in patterns if re.search(p, text, flags=re.IGNORECASE)]


def understand(question: str) -> QueryUnderstanding:
    q = " ".join(question.strip().split())
    low = q.lower()

    brief_hits = _any(_BRIEF_CUES, low)
    detailed_hits = _any(_DETAILED_CUES, low)
    explain_hits = _any(_EXPLAIN_CUES, low)
    example_hits = _any(_EXAMPLE_CUES, low)
    referent_hits = _any(_REFERENT_CUES, low)

    # Detailed wins over brief when both fire ("just explain it in detail").
    if detailed_hits:
        depth = "detailed"
    elif brief_hits and not explain_hits:
        depth = "brief"
    else:
        depth = "normal"

    wants_example = bool(example_hits)
    wants_explanation = bool(explain_hits) or depth == "detailed"

    # A short message full of pronouns and no content noun is leaning on the
    # conversation. Long, specific questions stand on their own even if they
    # contain "it".
    word_count = len(low.split())
    needs_context = bool(referent_hits) and (word_count <= 12 or len(referent_hits) >= 2)
    if _is_bare_request(low):
        needs_context = True
        referent_hits = referent_hits + ["bare request (no topic of its own)"]

    cues = brief_hits + detailed_hits + explain_hits + example_hits + referent_hits
    return QueryUnderstanding(
        question=q,
        depth=depth,
        wants_example=wants_example,
        wants_explanation=wants_explanation,
        needs_context=needs_context,
        cues=cues,
    )


def retrieval_config_for(u: QueryUnderstanding) -> dict:
    """
    Depth -> how much surrounding evidence to gather.

      brief     no neighbours; smaller budget. The user asked for one thing.
      normal    one neighbour each side (the Step 3 default).
      detailed  one neighbour each side and a larger budget, so the variable
                list AND the worked example both fit alongside the formula.

    An explicit request for an example is treated like "detailed" for
    retrieval purposes: the example is almost never in the matched chunk.

    Why brief uses a WIDER top_k:
      Measured: "What was Acme's total revenue in 2024?" had its gold chunk at
      rank 4. With neighbours on, expansion happened to rescue it; brief mode
      switched neighbours off and the answer became a false refusal. Depth may
      change how much SURROUNDING text we gather, but it must never lower the
      recall of the matches themselves — so brief takes five entries instead of
      three. Five bare chunks (~2200 chars) still cost less than three chunks
      plus their neighbours.
    """
    if u.depth == "brief" and not u.wants_example:
        return {"top_k": 5, "neighbour_window": 0, "budget_chars": 2500}
    if u.depth == "detailed" or u.wants_example:
        return {"top_k": 3, "neighbour_window": 1, "budget_chars": 6500}
    return {"top_k": 3, "neighbour_window": 1, "budget_chars": 5000}
