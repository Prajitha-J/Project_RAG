"""
live_es.py -- the Elasticsearch keyword leg for uploaded ("live") documents.

One index holds the chunks of every uploaded document; each hit is scoped by user_id and session_id (and doc_id) with filters, exactly like
the Postgres legs. Elasticsearch scores with BM25 over the chunk text (English analysis) and its heading path, matching ANY query word.
It is a third ranked list next to the vector leg and the Postgres any-word leg, merged by the same reciprocal-rank fusion in
live_db.search_live_chunks. Plain HTTP, no client library.

Nothing here falls back: if the service cannot be reached or answers with an error, the call raises, and the caller ends the turn with a
named message (turn_ledger.StageFailure) -- a search leg that silently returned nothing would look like "no match".
"""
from __future__ import annotations

import base64
import json
import logging
import os
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

URL = os.getenv("RAGCORE_ES_URL", "http://ragcore-es:9200")
USER = os.getenv("RAGCORE_ES_USER", "elastic")
INDEX = os.getenv("RAGCORE_LIVE_ES_INDEX", "ragcore_live_chunks")
TIMEOUT = float(os.getenv("RAGCORE_ES_TIMEOUT_SECONDS", "15"))

_MAPPING = {
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {"properties": {
        "doc_id": {"type": "keyword"}, "chunk_id": {"type": "integer"},
        "user_id": {"type": "long"}, "session_id": {"type": "long"},
        "content": {"type": "text", "analyzer": "english"},
        "heading": {"type": "text", "analyzer": "english"},
    }},
}
_index_ready = False


class ElasticsearchError(RuntimeError):
    """The search service could not be reached or answered with an error."""


def _password() -> str:
    pw = os.getenv("RAGCORE_ES_PASSWORD")
    if pw:
        return pw
    path = os.getenv("RAGCORE_ES_PASSWORD_FILE", "/tmp/es_pw")
    try:
        return open(path).read().strip()
    except OSError as exc:
        raise ElasticsearchError(f"no Elasticsearch password (RAGCORE_ES_PASSWORD or {path})") from exc


def _request(method: str, path: str, body=None, ndjson: bool = False) -> dict:
    data = None
    if body is not None:
        data = ("\n".join(json.dumps(b) for b in body) + "\n").encode() if ndjson else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, method=method, headers={
        "Authorization": "Basic " + base64.b64encode(f"{USER}:{_password()}".encode()).decode(),
        "Content-Type": "application/x-ndjson" if ndjson else "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise ElasticsearchError(f"Elasticsearch {method} {path} answered {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ElasticsearchError(f"Elasticsearch at {URL} could not be reached ({type(exc).__name__}: {exc})") from exc


def ensure_index() -> None:
    global _index_ready
    if _index_ready:
        return
    try:
        _request("GET", f"/{INDEX}")
    except ElasticsearchError as exc:
        if " 404" not in str(exc):
            raise
        _request("PUT", f"/{INDEX}", _MAPPING)
    _index_ready = True


def index_chunks(doc_id: str, user_id: int, session_id: int | None, chunks: list[dict]) -> int:
    """Index (or re-index) every chunk of one document. Returns the number indexed."""
    ensure_index()
    if not chunks:
        return 0
    lines: list[dict] = []
    for c in chunks:
        lines.append({"index": {"_index": INDEX, "_id": f"{doc_id}:{c['chunk_id']}"}})
        hp = c.get("heading_path") or []
        lines.append({"doc_id": str(doc_id), "chunk_id": int(c["chunk_id"]), "user_id": int(user_id),
                      "session_id": None if session_id is None else int(session_id),
                      "content": c.get("content") or "", "heading": " > ".join(hp) if isinstance(hp, list) else str(hp or "")})
    for start in range(0, len(lines), 400):
        res = _request("POST", "/_bulk?refresh=wait_for", lines[start:start + 400], ndjson=True)
        if res.get("errors"):
            first = next((i["index"]["error"] for i in res["items"] if i.get("index", {}).get("error")), {})
            raise ElasticsearchError(f"Elasticsearch could not index some chunks of {doc_id}: {first}")
    return len(chunks)


def delete_document(doc_id: str) -> None:
    ensure_index()
    _request("POST", f"/{INDEX}/_delete_by_query?refresh=true&conflicts=proceed",
             {"query": {"term": {"doc_id": str(doc_id)}}})


def search(user_id: int, session_id: int | None, query_text: str, doc_id: str | None, size: int) -> list[dict]:
    """[{doc_id, chunk_id, text_score}], best first: BM25 over the chunk text and heading path, any query word matching."""
    ensure_index()
    filters = [{"term": {"user_id": int(user_id)}}]
    if session_id is not None:
        filters.append({"term": {"session_id": int(session_id)}})
    if doc_id is not None:
        filters.append({"term": {"doc_id": str(doc_id)}})
    body = {"size": int(size), "_source": ["doc_id", "chunk_id"], "query": {"bool": {
        "filter": filters,
        "must": [{"multi_match": {"query": query_text, "fields": ["content", "heading^1.5"], "operator": "or", "type": "best_fields"}}]}}}
    res = _request("POST", f"/{INDEX}/_search", body)
    return [{"doc_id": h["_source"]["doc_id"], "chunk_id": h["_source"]["chunk_id"], "text_score": h["_score"]} for h in res["hits"]["hits"]]
