"""What ``forget`` leaves behind so a model cannot bring a memory back.

The forgotten atom cannot be that record: the next epoch may prune it, and an
agent repeating the text in its reply then stored it again as a new memory.
Each forgotten text leaves the hash of its normalised form instead, never the
text. Only an agent's own writes are refused. The user saying it again is new
testimony, and lifts the mark.
"""
from __future__ import annotations

import hashlib
import unicodedata

from .provenance import SOURCE_AGENT

_WHERE = "WHERE tenant_id = ? AND space = ? AND text_hash = ?"


def _text_hash(text: str) -> str:
    """One hash for a text however its case, its spacing and its last full
    stop fall. The rest of the punctuation counts: "the offset is 5" may be
    the correction of "the offset is -5"."""
    folded = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(folded.rstrip(" .!?。।؟").encode()).hexdigest()


def mark_statements(texts: list[str], tenant_id: str, space: str) -> list[tuple]:
    """The statements that record *texts* as forgotten in the space."""
    return [
        (
            "INSERT OR IGNORE INTO forgotten_texts (tenant_id, space, text_hash) VALUES (?, ?, ?)",
            (tenant_id, space, _text_hash(text)),
        )
        for text in texts
    ]


def refuses(db, text: str, tenant_id: str, space: str, source: str) -> bool:
    """Whether *source* may not write *text* in the space, because it was
    forgotten there and *source* is an agent."""
    key = (tenant_id, space, _text_hash(text))
    if db.fetchone(f"SELECT 1 FROM forgotten_texts {_WHERE}", key) is None:
        return False
    if source == SOURCE_AGENT:
        return True
    db.execute(f"DELETE FROM forgotten_texts {_WHERE}", key)
    return False
