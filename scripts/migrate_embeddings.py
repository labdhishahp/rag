"""
Re-embed stored documents with another embedding provider, safely.

Lives outside backend/ on purpose: it is an operator tool, never deployed.

------------------------------------------------------------------------------
WHAT IT CHANGES, AND WHAT IT NEVER TOUCHES
------------------------------------------------------------------------------
Changes:  chunks.embedding            (every chunk of each migrated document)
          documents.metadata          (embedding_provider/model/dimension,
                                       embedding_input_format, document_title,
                                       plus an embedding_migration record)
Never:    document_id, chunk_id, chunk text/metadata, sessions, turns.

The STORED chunk texts are re-embedded; documents are not re-chunked (the
original files are not in the database, and re-chunking would change chunk ids
that conversation history refers to). So every relationship survives as is.

------------------------------------------------------------------------------
STEPS
------------------------------------------------------------------------------
    inventory   read-only   what is there, and is it internally consistent
    backup      read-only   documents/chunks/sessions/turns -> local files,
                            with counts and sha256 in a manifest
    stage       read-only   embed every stored chunk with the target provider
                            IN MEMORY, validate, save to a local staging file.
                            Nothing is written to the database.
    apply       WRITES      requires --approved, --expect-host, --expect-documents
                            and --expect-chunks. Copies documents+chunks into
                            in-database backup tables first, then migrates one
                            document per transaction.
    verify      read-only   every document: one vector size, matching its
                            metadata, matching its provider
    rollback    WRITES      requires --approved. Restores embeddings + metadata
                            from the in-database backup tables, or --from-backup
                            DIR (the local files) if those are gone.

------------------------------------------------------------------------------
WHY IT CANNOT LEAVE A DOCUMENT MIXED
------------------------------------------------------------------------------
Each document is migrated inside ONE transaction that locks its rows, checks
they still match the staged snapshot (same chunk ids, same texts, same old
vectors), rewrites every chunk, re-counts, updates the metadata, and commits --
or rolls back as a whole. A failure part-way leaves earlier documents fully
migrated, later ones fully untouched, and the failing one as it was. Re-running
skips documents already migrated, so it resumes.

A request racing the migration reads metadata and chunks in separate queries
and could see one before and one after a commit. The API's dimension guard
(api/storage.py RetrieverCache.get) turns that into a 503 for that one request,
never into a search across mismatched vectors.

Usage (from the repository root):
    .venv/bin/python scripts/migrate_embeddings.py inventory
    .venv/bin/python scripts/migrate_embeddings.py backup  --out ~/rag-backups/2026-10-23
    .venv/bin/python scripts/migrate_embeddings.py stage   --out ~/rag-backups/2026-10-23/staging.npz
    .venv/bin/python scripts/migrate_embeddings.py apply   --staging ... --backup-dir ... \\
        --expect-host <pooler host> --expect-documents 7 --expect-chunks 536 --approved
    .venv/bin/python scripts/migrate_embeddings.py verify
    .venv/bin/python scripts/migrate_embeddings.py rollback --approved [--from-backup DIR]

The database comes from DATABASE_URL (the project .env, or --dsn-env NAME).
Only its host is ever printed.
"""

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "backend" / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")

from api.storage import _clean_dsn  # noqa: E402
from document_loader import _first_line  # noqa: E402
from embeddings import create_provider  # noqa: E402
from pipeline import embedding_inputs  # noqa: E402

BACKUP_DOCUMENTS = "embedding_migration_backup_documents"
BACKUP_CHUNKS = "embedding_migration_backup_chunks"
TABLES = ("documents", "chunks", "sessions", "turns")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def connect(dsn_env: str, autocommit: bool = True):
    import psycopg

    dsn = os.environ.get(dsn_env)
    if not dsn:
        sys.exit(f"{dsn_env} is not set.")
    dsn, _ = _clean_dsn(dsn)
    conn = psycopg.connect(dsn, autocommit=autocommit, prepare_threshold=None, connect_timeout=15)
    return conn, urlsplit(dsn).hostname or "(local socket)"


def load_documents(cur, lock: bool = False) -> list[dict]:
    cur.execute("SELECT document_id, metadata FROM documents ORDER BY created_at, document_id"
                + (" FOR UPDATE" if lock else ""))
    return [{"document_id": d, "metadata": m} for d, m in cur.fetchall()]


def load_chunks(cur, document_id: str, lock: bool = False) -> list[tuple[int, dict, bytes]]:
    cur.execute("SELECT chunk_id, metadata, embedding FROM chunks WHERE document_id = %s ORDER BY chunk_id"
                + (" FOR UPDATE" if lock else ""), (document_id,))
    return [(cid, meta, bytes(emb)) for cid, meta, emb in cur.fetchall()]


def title_for(meta: dict, chunks: list[tuple[int, dict, bytes]]) -> str:
    """
    The original file is not stored, so the title extract_title() would take
    from page 1 is re-derived from the first chunk's opening line -- the same
    fallback extract_title() itself uses -- and then the filename.
    """
    first = _first_line(chunks[0][1].get("text", "")) if chunks else ""
    stem = Path(meta.get("filename") or "").stem.replace("_", " ").replace("-", " ").strip()
    return " ".join((first or stem).split())[:150]


def consistency(meta: dict, chunks) -> list[str]:
    problems = []
    sizes = {len(e) for _, _, e in chunks}
    dim = meta.get("embedding_dimension")
    if len(sizes) > 1:
        problems.append(f"MIXED vector sizes {sorted(s // 4 for s in sizes)}")
    if dim and sizes and sizes != {int(dim) * 4}:
        problems.append(f"metadata says {dim}-d, vectors are {[s // 4 for s in sizes]}-d")
    if meta.get("chunk_count") is not None and int(meta["chunk_count"]) != len(chunks):
        problems.append(f"metadata chunk_count {meta['chunk_count']} != stored {len(chunks)}")
    return problems


# ------------------------------------------------------------------- read-only
def cmd_inventory(args):
    conn, host = connect(args.dsn_env)
    with conn, conn.cursor() as cur:
        print(f"database host: {host}")
        total = 0
        for doc in load_documents(cur):
            m, chunks = doc["metadata"], load_chunks(cur, doc["document_id"])
            total += len(chunks)
            problems = consistency(m, chunks)
            print(f"  {doc['document_id']}  {m.get('embedding_provider')}/{m.get('embedding_dimension')}d  "
                  f"format={m.get('embedding_input_format', 'plain')}  chunks={len(chunks):>4}  "
                  f"{m.get('filename')!r}  {'OK' if not problems else '; '.join(problems)}")
        print(f"documents={len(load_documents(cur))} chunks={total}")


def cmd_backup(args):
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier backup
    conn, host = connect(args.dsn_env)
    manifest = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "host": host, "tables": {}}
    with conn, conn.cursor() as cur:
        cur.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")  # one consistent snapshot
        for table in TABLES:
            cur.execute(f"SELECT * FROM {table}")
            cols = [c.name for c in cur.description]
            path = out / f"{table}.jsonl"
            n = 0
            with path.open("w") as f:
                for row in cur:
                    rec = {}
                    for col, val in zip(cols, row):
                        if isinstance(val, (bytes, memoryview)):
                            rec[col] = {"base64": base64.b64encode(bytes(val)).decode()}
                        elif isinstance(val, dt.datetime):
                            rec[col] = val.isoformat()
                        else:
                            rec[col] = val
                    f.write(json.dumps(rec) + "\n")
                    n += 1
            manifest["tables"][table] = {"rows": n, "sha256": sha(path.read_bytes())}
        cur.execute("COMMIT")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    os.chmod(out, 0o700)
    print(f"backup written to {out} (directory mode 700): "
          + ", ".join(f"{t}={v['rows']}" for t, v in manifest["tables"].items()))


def read_backup(path: Path) -> dict:
    path = Path(path).expanduser()
    manifest = json.loads((path / "manifest.json").read_text())
    for table, info in manifest["tables"].items():
        data = (path / f"{table}.jsonl").read_bytes()
        if sha(data) != info["sha256"]:
            sys.exit(f"backup {path}: {table}.jsonl checksum mismatch -- refusing to use it")
    return manifest


def cmd_stage(args):
    provider = create_provider(args.provider)
    conn, host = connect(args.dsn_env)
    staged, manifest = {}, {"host": host, "provider": provider.name, "model": provider.model_name,
                            "dimension": provider.dimension,
                            "input_format": getattr(provider, "input_format", "plain"), "documents": []}
    with conn, conn.cursor() as cur:
        for doc in load_documents(cur):
            did, meta = doc["document_id"], doc["metadata"]
            chunks = load_chunks(cur, did)
            problems = consistency(meta, chunks)
            if problems:
                sys.exit(f"{did}: refusing to stage an inconsistent document: {problems}")
            if meta.get("embedding_provider") == provider.name:
                print(f"  {did}  already {provider.name}; skipped")
                continue
            title = title_for(meta, chunks)
            chunk_dicts = [m for _, m, _ in chunks]
            vectors = provider.embed_texts(embedding_inputs(chunk_dicts, provider, title))
            if vectors.shape != (len(chunks), provider.dimension) or not np.isfinite(vectors).all():
                sys.exit(f"{did}: bad embedding output {vectors.shape}")
            norms = np.linalg.norm(vectors, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                sys.exit(f"{did}: vectors not unit-normalized (min {norms.min():.4f})")
            staged[did] = vectors.astype(np.float32)
            manifest["documents"].append({
                "document_id": did, "title": title, "chunk_ids": [c for c, _, _ in chunks],
                "text_sha256": sha(json.dumps([m.get("text", "") for m in chunk_dicts]).encode()),
                "old_vectors_sha256": sha(b"".join(e for _, _, e in chunks)),
                "old_provider": meta.get("embedding_provider"), "old_model": meta.get("embedding_model"),
                "old_dimension": meta.get("embedding_dimension"),
            })
            print(f"  {did}  {len(chunks):>4} chunks -> {vectors.shape[1]}-d  title={title!r}")
    out = Path(args.out).expanduser()
    np.savez(out, **staged)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"staged {len(staged)} documents to {out} (+ .json). Nothing was written to the database.")


def cmd_verify(args):
    conn, host = connect(args.dsn_env)
    bad = 0
    with conn, conn.cursor() as cur:
        print(f"database host: {host}")
        for doc in load_documents(cur):
            m, chunks = doc["metadata"], load_chunks(cur, doc["document_id"])
            problems = consistency(m, chunks)
            try:
                expected = create_provider(m.get("embedding_provider") or "gemini").dimension
                if int(m.get("embedding_dimension") or 0) != expected:
                    problems.append(f"provider {m.get('embedding_provider')} produces {expected}-d")
            except Exception as exc:  # noqa: BLE001 - an unbuildable provider is a finding, not a crash
                problems.append(f"provider unavailable here: {type(exc).__name__}")
            bad += bool(problems)
            print(f"  {doc['document_id']}  {m.get('embedding_provider')}/{m.get('embedding_dimension')}d "
                  f"chunks={len(chunks)}  {'OK' if not problems else 'PROBLEM: ' + '; '.join(problems)}")
    print("verify:", "all documents consistent" if not bad else f"{bad} document(s) need attention")
    return bad


# ---------------------------------------------------------------------- writes
def ensure_server_backup(cur, expect_docs: int, expect_chunks: int) -> None:
    """Copy documents+chunks into backup tables once. Never overwritten."""
    cur.execute("SELECT to_regclass(%s), to_regclass(%s)", (BACKUP_DOCUMENTS, BACKUP_CHUNKS))
    have_docs, have_chunks = cur.fetchone()
    if have_docs and have_chunks:
        print(f"  server-side backup tables already exist; keeping them (they hold the PRE-migration state)")
        return
    if have_docs or have_chunks:
        sys.exit("Only one of the backup tables exists -- inspect manually before continuing.")
    cur.execute(f"CREATE TABLE {BACKUP_DOCUMENTS} AS SELECT * FROM documents")
    cur.execute(f"CREATE TABLE {BACKUP_CHUNKS} AS SELECT * FROM chunks")
    cur.execute(f"SELECT (SELECT count(*) FROM {BACKUP_DOCUMENTS}), (SELECT count(*) FROM {BACKUP_CHUNKS})")
    if cur.fetchone() != (expect_docs, expect_chunks):
        sys.exit("Server-side backup row counts do not match; stopping before any change.")
    print(f"  server-side backup: {BACKUP_DOCUMENTS}, {BACKUP_CHUNKS}")


def cmd_apply(args):
    if not args.approved:
        sys.exit("apply writes to the database. Re-run with --approved once the plan is approved.")
    manifest = json.loads(Path(args.staging).expanduser().with_suffix(".json").read_text())
    staged = np.load(Path(args.staging).expanduser())
    backup = read_backup(args.backup_dir)
    conn, host = connect(args.dsn_env, autocommit=False)
    if host != args.expect_host:
        sys.exit(f"Connected to {host!r}, expected {args.expect_host!r}. Stopping.")
    if manifest["host"] != host or backup["host"] != host:
        sys.exit("Staging file or backup was made against a different database. Stopping.")

    with conn.cursor() as cur:
        cur.execute("SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)")
        counts = cur.fetchone()
        if counts != (args.expect_documents, args.expect_chunks):
            sys.exit(f"Live counts {counts} != expected {(args.expect_documents, args.expect_chunks)}. Stopping.")
        ensure_server_backup(cur, *counts)
        conn.commit()

    done = failed = 0
    for entry in manifest["documents"]:
        did = entry["document_id"]
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT metadata FROM documents WHERE document_id = %s FOR UPDATE", (did,))
                row = cur.fetchone()
                if row is None:
                    raise RuntimeError("document no longer exists")
                meta = row[0]
                if meta.get("embedding_provider") == manifest["provider"]:
                    conn.rollback()
                    print(f"  {did}  already {manifest['provider']}; skipped")
                    continue
                chunks = load_chunks(cur, did, lock=True)
                # Re-check against the snapshot the vectors were made from.
                if [c for c, _, _ in chunks] != entry["chunk_ids"]:
                    raise RuntimeError("chunk ids changed since staging")
                if sha(json.dumps([m.get("text", "") for _, m, _ in chunks]).encode()) != entry["text_sha256"]:
                    raise RuntimeError("chunk texts changed since staging")
                if sha(b"".join(e for _, _, e in chunks)) != entry["old_vectors_sha256"]:
                    raise RuntimeError("stored vectors changed since staging")
                vectors = staged[did]
                cur.executemany(
                    "UPDATE chunks SET embedding = %s WHERE document_id = %s AND chunk_id = %s",
                    [(vectors[i].tobytes(), did, cid) for i, (cid, _, _) in enumerate(chunks)],
                )
                cur.execute("SELECT count(*), count(*) FILTER (WHERE length(embedding) = %s) "
                            "FROM chunks WHERE document_id = %s", (manifest["dimension"] * 4, did))
                total, migrated = cur.fetchone()
                if total != len(chunks) or migrated != total:
                    raise RuntimeError(f"only {migrated}/{total} chunks carry the new vectors")
                cur.execute(
                    "UPDATE documents SET metadata = metadata || %s::jsonb WHERE document_id = %s",
                    (json.dumps({
                        "embedding_provider": manifest["provider"],
                        "embedding_model": manifest["model"],
                        "embedding_dimension": manifest["dimension"],
                        "embedding_input_format": manifest["input_format"],
                        "document_title": entry["title"],
                        "embedding_migration": {
                            "at": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "from_provider": entry["old_provider"], "from_model": entry["old_model"],
                            "from_dimension": entry["old_dimension"],
                        },
                    }), did),
                )
            conn.commit()
            done += 1
            print(f"  {did}  migrated {len(chunks)} chunks")
        except Exception as exc:  # noqa: BLE001 - per-document isolation is the point
            conn.rollback()
            failed += 1
            print(f"  {did}  FAILED, rolled back, document unchanged: {exc}")
            if not args.continue_on_error:
                break
    conn.close()
    print(f"apply: migrated={done} failed={failed}. Run `verify` next.")
    return failed


def cmd_rollback(args):
    if not args.approved:
        sys.exit("rollback writes to the database. Re-run with --approved.")
    conn, host = connect(args.dsn_env, autocommit=False)
    print(f"database host: {host}")
    with conn.cursor() as cur:
        if args.from_backup:
            backup = read_backup(args.from_backup)
            if backup["host"] != host:
                sys.exit("That backup was taken from a different database. Stopping.")
            path = Path(args.from_backup).expanduser()
            documents = {json.loads(l)["document_id"]: json.loads(l)["metadata"]
                         for l in (path / "documents.jsonl").read_text().splitlines()}
            chunks: dict[str, list] = {}
            for line in (path / "chunks.jsonl").read_text().splitlines():
                rec = json.loads(line)
                chunks.setdefault(rec["document_id"], []).append(
                    (base64.b64decode(rec["embedding"]["base64"]), rec["document_id"], rec["chunk_id"]))
        else:
            cur.execute("SELECT to_regclass(%s), to_regclass(%s)", (BACKUP_DOCUMENTS, BACKUP_CHUNKS))
            if None in cur.fetchone():
                sys.exit("No server-side backup tables. Use --from-backup DIR.")
            cur.execute(f"SELECT document_id, metadata FROM {BACKUP_DOCUMENTS}")
            documents = dict(cur.fetchall())
            cur.execute(f"SELECT embedding, document_id, chunk_id FROM {BACKUP_CHUNKS}")
            chunks = {}
            for emb, did, cid in cur.fetchall():
                chunks.setdefault(did, []).append((bytes(emb), did, cid))
        conn.commit()

    restored = 0
    for did, meta in documents.items():
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM documents WHERE document_id = %s FOR UPDATE", (did,))
            if cur.fetchone() is None:
                conn.rollback()
                print(f"  {did}  no longer exists; nothing to restore")
                continue
            cur.executemany("UPDATE chunks SET embedding = %s WHERE document_id = %s AND chunk_id = %s",
                            chunks.get(did, []))
            cur.execute("UPDATE documents SET metadata = %s::jsonb WHERE document_id = %s",
                        (json.dumps(meta), did))
        conn.commit()
        restored += 1
        print(f"  {did}  restored to {meta.get('embedding_provider')}/{meta.get('embedding_dimension')}d")
    conn.close()
    print(f"rollback: restored {restored} documents. Run `verify` next.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dsn-env", default="DATABASE_URL")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    sub.add_parser("verify")
    b = sub.add_parser("backup"); b.add_argument("--out", required=True)
    s = sub.add_parser("stage"); s.add_argument("--out", required=True); s.add_argument("--provider", default="openai")
    a = sub.add_parser("apply")
    a.add_argument("--staging", required=True); a.add_argument("--backup-dir", required=True)
    a.add_argument("--expect-host", required=True)
    a.add_argument("--expect-documents", type=int, required=True)
    a.add_argument("--expect-chunks", type=int, required=True)
    a.add_argument("--approved", action="store_true"); a.add_argument("--continue-on-error", action="store_true")
    r = sub.add_parser("rollback"); r.add_argument("--approved", action="store_true"); r.add_argument("--from-backup")
    args = ap.parse_args()
    result = {"inventory": cmd_inventory, "backup": cmd_backup, "stage": cmd_stage, "apply": cmd_apply,
              "verify": cmd_verify, "rollback": cmd_rollback}[args.cmd](args)
    sys.exit(1 if result else 0)


if __name__ == "__main__":
    main()
