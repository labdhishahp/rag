"""Liveness/readiness for deployment monitoring."""

import os
import time
from concurrent.futures import ThreadPoolExecutor, wait

from fastapi import APIRouter, Request

from ..config import settings
from ..rag_bridge import (
    EMBEDDING_FALLBACK,
    EMBEDDING_PRIMARY,
    EMBEDDING_PROVIDERS,
    EmbeddingError,
)

router = APIRouter(tags=["health"])

# Whether a provider is CONFIGURED (a key is present) says nothing about whether
# it WORKS: production reported Hugging Face "available" for weeks while every
# call to it returned 402 "no remaining credits". So each configured provider
# is exercised with one minimal real call.
#
# /health is unauthenticated, so the results are cached per instance: however
# often it is polled, an instance spends at most one tiny call per provider per
# TTL. The probes run concurrently under one deadline so a hung provider cannot
# hang the health check with it.
PROBE_TTL_SECONDS = int(os.getenv("HEALTH_PROBE_TTL_SECONDS", "300"))
PROBE_DEADLINE_SECONDS = 10.0
_probe_cache: dict[str, tuple[float, str | None]] = {}
_executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="health-probe")


def _probe_all(probes: dict) -> dict[str, str | None]:
    """name -> None if the probe succeeded, else why not. Cached for the TTL."""
    now = time.monotonic()
    results, due = {}, {}
    for name, probe in probes.items():
        cached = _probe_cache.get(name)
        if cached and now - cached[0] < PROBE_TTL_SECONDS:
            results[name] = cached[1]
        else:
            due[name] = _executor.submit(probe)
    if due:
        wait(due.values(), timeout=PROBE_DEADLINE_SECONDS)
        for name, future in due.items():
            if not future.done():
                # Not cached: a slow answer is not a verdict, so ask again next time.
                results[name] = "probe timed out"
                continue
            exc = future.exception()
            results[name] = None if exc is None else str(exc)[:200]
            _probe_cache[name] = (now, results[name])
    return results


@router.get("/health")
def health(request: Request):
    state = request.app.state.rag_state
    storage_ok, storage_error = state.storage.healthy()

    # Report each provider separately: the primary being down blocks new
    # uploads, but a provider being down also makes documents ALREADY indexed
    # by it unanswerable, so an operator needs to see them individually.
    embedders, embedding = {}, {}
    for name in EMBEDDING_PROVIDERS:
        try:
            embedders[name] = state.provider(name)
        except EmbeddingError as exc:
            embedding[name] = {"available": False, "configured": False, "error": str(exc)}

    llms = {name: state._llms[name] for name, err in state.llm_status.items() if err is None}

    probes = {f"embedding:{n}": p.probe for n, p in embedders.items()}
    probes.update({f"llm:{n}": c.probe for n, c in llms.items()})
    live = _probe_all(probes)

    for name, provider in embedders.items():
        error = live[f"embedding:{name}"]
        embedding[name] = {
            "available": error is None,
            "configured": True,
            "model": provider.model_name,
            "dimension": provider.dimension,
            **({} if error is None else {"error": error}),
        }

    llm = {}
    for name, err in state.llm_status.items():
        error = err if err is not None else live[f"llm:{name}"]
        llm[name] = {
            "available": error is None,
            "configured": err is None,
            **({} if error is None else {"error": error}),
        }

    primary_ok = embedding.get(EMBEDDING_PRIMARY, {}).get("available", False)
    default_llm_ok = llm.get(settings.llm_provider, {}).get("available", False)
    return {
        # "ok" only when what a NEW request needs is verified working: the
        # database, the provider new uploads are embedded with, and the model
        # that answers by default. Anything less is "degraded".
        "status": "ok" if (storage_ok and primary_ok and default_llm_ok) else "degraded",
        # What new uploads are embedded with -- read from configuration, not
        # restated here, so it cannot claim a provider that is not in use.
        "embedding_primary": EMBEDDING_PRIMARY,
        "embedding_fallback": EMBEDDING_FALLBACK or None,
        "embedding_providers": embedding,
        # Per provider, so the UI can offer only what will actually answer.
        "llm_providers": llm,
        "llm_default": settings.llm_provider,
        "llm_configured": any(v["available"] for v in llm.values()),
        "probe_ttl_seconds": PROBE_TTL_SECONDS,
        "storage": type(state.storage).__name__,
        "storage_ok": storage_ok,
        "storage_error": storage_error,
    }
