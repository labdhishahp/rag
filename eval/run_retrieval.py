"""
Retrieval + context evaluation. ZERO LLM calls, so it can run on every change.

Answers one question: after retrieval and context expansion, does the evidence
the LLM would receive actually contain the answer — and how much noise came
with it?

Per gold question:
    gold_in_entries    a gold chunk is among the raw top-k similarity hits
    gold_in_context    a gold chunk is in the final context (after expansion)
    context_precision  chars from gold chunks / total context chars
    context_chars      size of the evidence block
    best_similarity    top hit score (drives the evidence gate)
    n_entries / n_expanded / n_passages

Aggregates per document and overall. Gold is specified as TEXT NEEDLES, not
chunk ids, because ids shift whenever chunking changes; needles are resolved
to chunk ids at run time and unresolved needles are reported loudly.

Usage:
    ./.venv/bin/python eval/run_retrieval.py --tag pre-step4
    ./.venv/bin/python eval/run_retrieval.py --tag post-step4
    ./.venv/bin/python eval/run_retrieval.py --compare pre-step4 post-step4
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from chunker import chunk_pages  # noqa: E402
from context_builder import build_context  # noqa: E402
from document_loader import extract_title, load_document_from_bytes  # noqa: E402
from embeddings import create_provider  # noqa: E402
from pipeline import embedding_inputs, make_document_id  # noqa: E402
from retriever import Retriever  # noqa: E402
from vector_store import VectorStore  # noqa: E402

GOLD_PATH = PROJECT_ROOT / "eval" / "gold.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
TOP_K = 3


def load_gold(path: Path = GOLD_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def resolve_gold(chunks: list[dict], needles: list[str]) -> list[int]:
    ids = set()
    for needle in needles:
        n = norm(needle)
        ids.update(c["chunk_id"] for c in chunks if n in norm(c["text"]))
    return sorted(ids)


class DocIndex:
    def __init__(self, path: Path, model):
        data = path.read_bytes()
        pages = load_document_from_bytes(data, path.name)
        self.chunks = chunk_pages(
            pages, 500, 50, document_name=path.name, document_id=make_document_id(data)
        )
        self.store = VectorStore(dimension=model.dimension)
        # Through the pipeline's own function, so this measures what is indexed.
        inputs = embedding_inputs(self.chunks, model, extract_title(data, path.name))
        self.store.add(model.embed_texts(inputs), self.chunks)
        self.retriever = Retriever(model, self.store)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}


def evaluate(tag: str, provider: str = "huggingface", top_k: int = TOP_K,
             gold_path: Path = GOLD_PATH, input_format: str | None = None,
             floors: tuple[float, float] | None = None) -> dict:
    """
    provider / top_k exist so that "should we change the embedding provider or
    top_k?" is answered by this harness, not by opinion. Run once per variant
    with a distinct tag, then --compare.

    The provider is named explicitly rather than falling back, because a
    measurement that silently changed embedding space halfway would be
    meaningless.
    """
    gold = load_gold(gold_path)
    model = create_provider(provider)
    # Both overrides exist so a before/after comparison runs the SAME code and
    # varies exactly one thing. Neither is a production setting.
    if input_format:
        model.input_format = input_format
    if floors:
        model.hard_floor, model.soft_floor = floors
    indexes: dict[str, DocIndex] = {}
    rows = []
    skipped = []

    for item in gold:
        path = PROJECT_ROOT / item["doc"]
        if not path.exists():
            skipped.append(item["id"])
            continue
        if item["doc"] not in indexes:
            indexes[item["doc"]] = DocIndex(path, model)
        idx = indexes[item["doc"]]

        gold_ids = resolve_gold(idx.chunks, item["gold"])
        if item["answerable"] and not gold_ids:
            print(f"  !! {item['id']}: gold needle not found in any chunk: {item['gold']}")

        t0 = time.perf_counter()
        entries = idx.retriever.retrieve(item["question"], top_k=top_k)
        ctx = build_context(entries, idx.store, debug=False,
                            hard_floor=model.hard_floor, soft_floor=model.soft_floor)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        covered = [cid for p in ctx.passages for cid in p.chunk_ids]
        entry_ids = [e["chunk_id"] for e in entries]
        gold_chars = sum(len(idx.by_id[cid]["text"]) for cid in covered if cid in gold_ids)

        rows.append(
            {
                "id": item["id"],
                "doc": item["doc"],
                "type": item["type"],
                "answerable": item["answerable"],
                "gold_ids": gold_ids,
                "entry_ids": entry_ids,
                "expanded_ids": ctx.expanded_chunk_ids,
                "context_ids": covered,
                "gold_in_entries": bool(set(gold_ids) & set(entry_ids)),
                "gold_in_context": bool(set(gold_ids) & set(covered)),
                "context_precision": (gold_chars / ctx.total_chars) if ctx.total_chars else 0.0,
                "context_chars": ctx.total_chars,
                "n_passages": len(ctx.passages),
                "n_expanded": len(ctx.expanded_chunk_ids),
                "best_similarity": entries[0]["similarity"] if entries else 0.0,
                "elapsed_ms": elapsed_ms,
            }
        )

    summary = summarise(rows, model.hard_floor)
    result = {
        "tag": tag,
        "gold_file": gold_path.name,
        "input_format": getattr(model, "input_format", "plain"),
        "floors": [model.hard_floor, model.soft_floor],
        "top_k": top_k,
        "embedding_provider": provider,
        "embedding_model": model.model_name,
        "embedding_dimension": model.dimension,
        "skipped": skipped,
        "rows": rows,
        "summary": summary,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{tag}.json").write_text(json.dumps(result, indent=2))
    return result


def summarise(rows: list[dict], hard_floor: float) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    absent = [r for r in rows if not r["answerable"]]

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    overall = {
        "n_answerable": len(answerable),
        "n_absent": len(absent),
        "gold_in_entries": mean([r["gold_in_entries"] for r in answerable]),
        "gold_in_context": mean([r["gold_in_context"] for r in answerable]),
        "context_precision": mean([r["context_precision"] for r in answerable]),
        "context_chars_answerable": mean([r["context_chars"] for r in answerable]),
        "context_chars_absent": mean([r["context_chars"] for r in absent]),
        "absent_best_similarity_max": max([r["best_similarity"] for r in absent], default=0.0),
        "answerable_best_similarity_min": min([r["best_similarity"] for r in answerable], default=0.0),
        "mean_elapsed_ms": mean([r["elapsed_ms"] for r in rows]),
        # What the user experiences, not just what retrieval found. Below the
        # hard floor the evidence gate refuses without calling the LLM, so:
        #   covered    answerable, NOT refused, and the gold chunk is in context
        #   rejected   absent, refused (the correct outcome)
        #   false_rej  answerable but refused -- an answer the user never gets
        "answerable_covered": mean([r["gold_in_context"] and r["best_similarity"] >= hard_floor
                                    for r in answerable]),
        "absent_rejected": mean([r["best_similarity"] < hard_floor for r in absent]),
        "answerable_false_rejected": mean([r["best_similarity"] < hard_floor for r in answerable]),
    }
    per_doc = {}
    for doc in sorted({r["doc"] for r in rows}):
        sub = [r for r in answerable if r["doc"] == doc]
        per_doc[doc] = {
            "n": len(sub),
            "gold_in_entries": mean([r["gold_in_entries"] for r in sub]),
            "gold_in_context": mean([r["gold_in_context"] for r in sub]),
            "context_precision": mean([r["context_precision"] for r in sub]),
            "context_chars": mean([r["context_chars"] for r in sub]),
        }
    return {"overall": overall, "per_doc": per_doc}


def print_report(result: dict) -> None:
    s = result["summary"]["overall"]
    print(f"\n=== RETRIEVAL EVAL [{result['tag']}]  top_k={result['top_k']}  "
          f"model={result.get('embedding_model', 'default')} ===")
    if result["skipped"]:
        print(f"  skipped (document missing): {result['skipped']}")
    print(f"  answerable questions      : {s['n_answerable']}   absent: {s['n_absent']}")
    print(f"  floors (hard, soft)       : {result.get('floors')}   input={result.get('input_format')}   gold={result.get('gold_file')}")
    print(f"  gold in entries (recall@k): {s['gold_in_entries']:.2f}")
    print(f"  answerable covered        : {s['answerable_covered']:.2f}   (gold in context AND not refused)")
    print(f"  absent rejected           : {s['absent_rejected']:.2f}   answerable falsely rejected: {s['answerable_false_rejected']:.2f}")
    print(f"  gold in context           : {s['gold_in_context']:.2f}   <- what the LLM actually sees")
    print(f"  context precision         : {s['context_precision']:.2f}   (gold chars / context chars)")
    print(f"  context chars, answerable : {s['context_chars_answerable']:.0f}")
    print(f"  context chars, absent     : {s['context_chars_absent']:.0f}")
    print(f"  best-sim: absent max      : {s['absent_best_similarity_max']:.3f}   answerable min: {s['answerable_best_similarity_min']:.3f}")
    print(f"  mean retrieval+build time : {s['mean_elapsed_ms']:.0f} ms")
    print("\n  per document:")
    for doc, d in result["summary"]["per_doc"].items():
        print(f"    {Path(doc).name:<22} n={d['n']:<2} entries={d['gold_in_entries']:.2f} "
              f"context={d['gold_in_context']:.2f} precision={d['context_precision']:.2f} chars={d['context_chars']:.0f}")
    print("\n  misses (answerable, gold NOT in context):")
    for r in result["rows"]:
        if r["answerable"] and not r["gold_in_context"]:
            print(f"    {r['id']}  gold={r['gold_ids']} entries={r['entry_ids']} best={r['best_similarity']:.3f}")
    print("\n  best similarity per question (for choosing floors):")
    for kind in (True, False):
        vals = sorted((r["best_similarity"], r["id"]) for r in result["rows"] if r["answerable"] is kind)
        print(f"    {'answerable' if kind else 'absent    '}: " + " ".join(f"{i}={v:.3f}" for v, i in vals))


def compare(tag_a: str, tag_b: str) -> None:
    a = json.loads((RESULTS_DIR / f"{tag_a}.json").read_text())
    b = json.loads((RESULTS_DIR / f"{tag_b}.json").read_text())
    sa, sb = a["summary"]["overall"], b["summary"]["overall"]
    print(f"\n=== COMPARE  {tag_a}  ->  {tag_b} ===")
    for key in ["gold_in_entries", "gold_in_context", "context_precision",
                "context_chars_answerable", "context_chars_absent"]:
        va, vb = sa[key], sb[key]
        arrow = "up" if vb > va else ("down" if vb < va else "same")
        fmt = "{:.0f}" if "chars" in key else "{:.2f}"
        print(f"  {key:<26} {fmt.format(va):>8} -> {fmt.format(vb):>8}   {arrow}")
    ra = {r["id"]: r for r in a["rows"]}
    rb = {r["id"]: r for r in b["rows"]}
    print("\n  per-question changes:")
    for qid in sorted(set(ra) & set(rb)):
        x, y = ra[qid], rb[qid]
        if x["gold_in_context"] != y["gold_in_context"] or abs(x["context_chars"] - y["context_chars"]) > 200:
            print(f"    {qid}: in_context {x['gold_in_context']}->{y['gold_in_context']}  "
                  f"chars {x['context_chars']}->{y['context_chars']}  "
                  f"ids {x['context_ids']}->{y['context_ids']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="adhoc")
    ap.add_argument("--provider", default="huggingface",
                    help="embedding provider to measure: huggingface | gemini | openai")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"))
    ap.add_argument("--gold", type=Path, default=GOLD_PATH,
                    help="question set: eval/gold.jsonl (held-out test) or eval/dev.jsonl (tuning)")
    ap.add_argument("--input-format", choices=["plain", "title-v1"],
                    help="override the provider's embedding input format (before/after runs)")
    ap.add_argument("--floors", type=float, nargs=2, metavar=("HARD", "SOFT"),
                    help="override the provider's similarity floors (evaluate candidates)")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    print_report(evaluate(args.tag, provider=args.provider, top_k=args.top_k,
                          gold_path=args.gold, input_format=args.input_format,
                          floors=tuple(args.floors) if args.floors else None))


if __name__ == "__main__":
    main()
