"""A forgotten memory is brought back by the user or by nobody."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from smrti import Smrti
from smrti.extraction import extract
from smrti.servers import proxy
from smrti.servers.mcp import handle_tool

AGENT = {"source": "agent"}


@pytest.fixture
def mem(tmp_path):
    return Smrti(db_path=str(tmp_path / "memory.db"), tenant_id="t", write_space="s")


def _recalled(mem, query: str) -> list[str]:
    return [r.atom.content for r in mem.recall(query, min_confidence=0.0)]


def test_an_agent_cannot_restore_what_was_forgotten_even_after_it_was_pruned(mem):
    """The agent repeating the text in a reply stored it again, and recall
    returned it as if it had never been forgotten."""
    mem.forget(atom_ids=[mem.remember("I live in Berlin", valence=0.0)])
    mem.atomspace.delete_atoms(
        [r["id"] for r in mem.db.fetchall("SELECT id FROM atoms")], "t")

    assert mem.remember("I live in Berlin", valence=0.0, metadata=AGENT) == ""
    assert mem.remember("i live  in\nberlin.", valence=0.0, metadata=AGENT) == ""
    assert mem.believe("I live in Berlin", 0.9, evidence="said so", source="agent") == ""
    assert handle_tool(mem, "smrti_remember", {"content": "I live in Berlin", **AGENT})["status"] == "forgotten"
    assert handle_tool(
        mem, "smrti_believe", {"statement": "I live in Berlin", "probability": 0.9, **AGENT}
    )["status"] == "forgotten"
    assert _recalled(mem, "where do I live") == []

    assert mem.remember("I live in Bern", valence=0.0, metadata=AGENT)


def test_a_correction_that_differs_by_a_sign_is_not_a_restatement(mem):
    mem.forget(atom_ids=[mem.remember("the offset is -5", valence=0.0)])

    assert mem.remember("the offset is 5", valence=0.0, metadata=AGENT)


def test_the_user_saying_it_again_brings_it_back_for_everyone(mem):
    mem.forget(atom_ids=[mem.remember("I live in Berlin", valence=0.0)])

    with patch.object(proxy, "get_mem", return_value=mem):
        assert proxy._remember_now("I live in Berlin", "t", "s", "agent", None) == ""
        assert proxy._remember_now("I live in Berlin", "t", "s", "user", None)
    assert _recalled(mem, "where do I live") == ["I live in Berlin"]
    assert mem.believe("I live in Berlin", 0.9, source="agent")


def test_the_mark_stays_in_its_space_and_goes_with_it(mem, tmp_path):
    other = Smrti(db_path=str(tmp_path / "memory.db"), tenant_id="u", write_space="s")
    mem.forget(atom_ids=[mem.remember("I live in Berlin", valence=0.0)])

    assert other.remember("I live in Berlin", valence=0.0, metadata=AGENT)
    mem.clear_space()
    assert mem.remember("I live in Berlin", valence=0.0, metadata=AGENT)


def test_an_agent_turn_does_not_extract_a_forgotten_claim_or_rule_again(mem):
    def extract_from(text, source, entities, claims):
        episode = mem.remember(text, valence=0.0, metadata={"source": source})
        ids = extract._resolve_ner_entities(entities, episode, mem, source)
        extract._link_claims(claims, ids, mem, episode, source)
        return episode

    def current():
        return {
            r["label"] for r in mem.db.fetchall(
                """SELECT CASE WHEN a.type = 'relation' THEN a.relation ELSE a.label END AS label
                   FROM atoms a WHERE (a.type = 'belief' OR a.relation = 'lives_in')
                   AND json_extract(a.metadata, '$.forgotten') IS NULL""")
        }

    entities = [{"name": "Alice", "type": "person"}, {"name": "never use tabs", "type": "constraint"}]
    claims = [{"subject": "Alice", "predicate": "lives_in", "object": "Berlin"}]
    said = extract_from("Alice lives in Berlin and never uses tabs", "user", entities, claims)
    assert current() == {"lives_in", "never use tabs"}

    mem.forget(atom_ids=[said], cascade=True)
    extract_from("Noted: Berlin, and no tabs", "agent", entities, claims)
    assert current() == set()

    extract_from("Again: I am in Berlin, no tabs", "user", entities, claims)
    assert current() == {"lives_in", "never use tabs"}
