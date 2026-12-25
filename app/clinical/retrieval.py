"""Evidence retrieval over the verified clinical knowledge files (BM25 via SQLite FTS5).

The index is built once per process, in memory, from data/clinical/*.json:
symptom patterns, treatment protocols and medicine records. Every passage keeps
its source references and the review status of the file it came from, so a
recommendation can always be traced to the records that support it.

No language model is involved; the retrieved passages are data, and the
consultation states only what they contain.
"""

from __future__ import annotations

import re
import sqlite3
import threading

from app.clinical import clinical_knowledge as ck

_LOCK = threading.Lock()
_INDEX: dict = {}


def _passages() -> list[dict]:
    passages = []
    rules = ck.rules()
    rules_status = (rules.get("meta") or {}).get("review_status", "")
    for pattern in rules.get("patterns") or []:
        passages.append({
            "id": f"pattern:{pattern['id']}", "kind": "condition", "title": pattern.get("label", pattern["id"]),
            "text": " ".join([pattern.get("explanation", ""), pattern.get("evaluation", ""),
                              " ".join(pattern.get("warning_signs") or [])]),
            "keywords": " ".join(sum((list(g) for g in pattern.get("requires_any") or []),
                                     list(pattern.get("requires_all") or []))),
            "sources": [s.strip() for s in (pattern.get("source") or "").split(";") if s.strip()],
            "review_status": rules_status,
        })
    protocols = ck.protocols()
    protocol_status = (protocols.get("meta") or {}).get("review_status", "")
    for protocol in protocols.get("protocols") or []:
        passages.append({
            "id": f"protocol:{protocol['id']}", "kind": "protocol", "title": protocol.get("title", protocol["id"]),
            "text": " ".join(list(protocol.get("supportive_care") or []) + list(protocol.get("follow_up") or [])
                             + list(protocol.get("not_recommended") or [])),
            "keywords": " ".join(protocol.get("applies_to_patterns") or []),
            "sources": list(protocol.get("sources") or []),
            "review_status": protocol_status,
        })
    medicines = ck.medicines()
    medicine_status = (medicines.get("meta") or {}).get("review_status", "")
    for key, spec in (medicines.get("ingredients") or {}).items():
        passages.append({
            "id": f"medicine:{key}", "kind": "medicine", "title": spec.get("generic_name", key),
            "text": " ".join(list(spec.get("indications") or []) + list(spec.get("warnings") or [])
                             + list((spec.get("condition_cautions") or {}).values())),
            "keywords": " ".join(spec.get("aliases") or [key]),
            "sources": list(spec.get("sources") or []),
            "review_status": medicine_status,
        })
    return passages


def _build():
    passages = _passages()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(pid UNINDEXED, title, keywords, body, "
                 "tokenize='porter unicode61')")
    conn.executemany("INSERT INTO docs (pid, title, keywords, body) VALUES (?, ?, ?, ?)",
                     [(p["id"], p["title"], p["keywords"], p["text"]) for p in passages])
    return {"conn": conn, "passages": {p["id"]: p for p in passages}}


def _index():
    index = _INDEX.get("value")
    if index is None:
        with _LOCK:
            index = _INDEX.get("value")
            if index is None:
                index = _build()
                _INDEX["value"] = index
    return index


def reset() -> None:
    """Rebuild on next use (tests swap knowledge files)."""
    with _LOCK:
        index = _INDEX.pop("value", None)
        if index:
            index["conn"].close()


def search(query: str, limit: int = 8, kinds: tuple[str, ...] | None = None) -> list[dict]:
    """Passages matching ``query`` ranked by BM25 (best first)."""
    terms = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 2]
    if not terms:
        return []
    index = _index()
    match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
    with _LOCK:
        rows = index["conn"].execute(
            "SELECT pid, bm25(docs, 0.0, 4.0, 3.0, 1.0) AS score FROM docs WHERE docs MATCH ? "
            "ORDER BY score LIMIT ?", (match, limit * 3)).fetchall()
    results = []
    for pid, score in rows:
        passage = index["passages"][pid]
        if kinds and passage["kind"] not in kinds:
            continue
        results.append(dict(passage, score=round(-score, 4)))
        if len(results) >= limit:
            break
    return results


def evidence_for(symptom_labels: list[str], pattern_ids: list[str], protocol_id: str | None,
                 ingredient_keys: list[str]) -> list[dict]:
    """Evidence that supports a draft: the matched records first, then ranked related passages."""
    index = _index()
    chosen: list[dict] = []
    required = [f"pattern:{p}" for p in pattern_ids]
    if protocol_id:
        required.append(f"protocol:{protocol_id}")
    required += [f"medicine:{k}" for k in ingredient_keys]
    for pid in required:
        passage = index["passages"].get(pid)
        if passage:
            chosen.append(dict(passage, score=None, matched=True))
    seen = {p["id"] for p in chosen}
    query = " ".join(symptom_labels + [p.replace("_", " ") for p in pattern_ids])
    for passage in search(query, limit=6):
        if passage["id"] not in seen:
            chosen.append(dict(passage, matched=False))
            seen.add(passage["id"])
    return chosen
