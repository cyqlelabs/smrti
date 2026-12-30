"""The encoder reads 128 tokens and drops the rest: what a long text says after
them is embedded in windows of its own."""
from __future__ import annotations

import pytest

from smrti import Smrti
from smrti.core import embed as embed_module
from smrti.core.db import clear_registry

FILLER = (
    "The quarterly review went over the hiring plan, the office lease and the budget for travel. "
    "Several people asked about the parking spaces and the new coffee machine on the third floor. "
)
LONG = FILLER * 8 + "By the way, my sister Laura adopted a parrot called Pistachio."


@pytest.fixture
def mem(tmp_path):
    m = Smrti(db_path=str(tmp_path / "memory.db"), tenant_id="t", write_space="s")
    yield m
    clear_registry()


def _windows(mem) -> tuple[int, int]:
    return tuple(
        mem.db.fetchone(f"SELECT COUNT(*) AS n FROM {table}")["n"]
        for table in ("atom_windows", "vec_windows")
    )


def _similarity(mem, atom_id: str) -> float:
    results = mem.recall("what pet does Laura have?", top_k=20, min_confidence=0.0, boost=False)
    return next((r.similarity for r in results if r.atom.id == atom_id), 0.0)


def test_what_a_long_message_says_at_its_end_is_found(mem):
    """Recall saw only the opening, so the fact was as far from the question
    as the office lease is."""
    buried = mem.remember(LONG, valence=0.0)
    opening_only = mem.remember(FILLER * 8, valence=0.0)
    for n in range(5):
        mem.remember(f"The dentist moved the appointment to {n + 1} pm.", valence=0.0)

    ranked = [r.atom.id for r in mem.recall("what pet does Laura have?", top_k=3, min_confidence=0.0)]

    assert ranked[0] == buried
    assert _similarity(mem, buried) > _similarity(mem, opening_only) + 0.2


def test_a_warning_at_the_end_of_a_long_message_is_found(mem):
    """Warnings are scored on their stored vectors, apart from the probe."""
    warning = mem.remember(FILLER * 8 + "Never restart the payments server at noon.", valence=-0.9)

    found = mem.find_warnings("should I restart the payments server at noon?")

    assert [r.atom.id for r in found] == [warning]


def test_a_long_memory_s_windows_go_when_it_changes_or_goes(mem):
    changed, forgotten, deleted = (mem.remember(f"{n}. {LONG}", valence=0.0) for n in range(3))
    each = _windows(mem)[0] // 3
    assert _windows(mem) == (3 * each, 3 * each) and each > 1

    atom = mem.atomspace.get_atom(changed, "t", "s")
    atom.label = atom.content = "Laura has a parrot."
    mem.atomspace.update_atom(atom)
    assert _windows(mem) == (2 * each, 2 * each)
    mem.forget(atom_ids=[forgotten])
    assert _windows(mem) == (each, each)
    mem.atomspace.delete_atoms([deleted], "t")
    assert _windows(mem) == (0, 0)


def test_an_older_file_gains_the_windows_of_its_long_memories(tmp_path):
    path = str(tmp_path / "old.db")
    mem = Smrti(db_path=path, tenant_id="t", write_space="s")
    buried = mem.remember(LONG, valence=0.0)
    after = _similarity(mem, buried)
    mem.db.execute("DELETE FROM atom_windows")
    mem.db.meta_set("vector_format", "2")
    clear_registry()

    mem = Smrti(db_path=path, tenant_id="t", write_space="s")
    assert _similarity(mem, buried) < after - 0.2
    mem.reflect()
    assert _similarity(mem, buried) == pytest.approx(after, abs=1e-3)
    clear_registry()


def test_a_pasted_file_costs_a_bounded_number_of_windows(mem, monkeypatch):
    monkeypatch.setattr(embed_module, "_MAX_WINDOWS", 4)
    mem.remember(FILLER * 40, valence=0.0)

    assert _windows(mem) == (3, 3)
