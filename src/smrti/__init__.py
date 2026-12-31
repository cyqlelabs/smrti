"""Smrti: AtomSpace-inspired memory + personality engine for AI agents."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading

try:
    from smrti._version import __version__
except ModuleNotFoundError:
    __version__ = "0.0.0.dev0"

from smrti.core.db import Database, fts_delete, get_database, vec_delete
from smrti.core.embed import EmbeddingProvider, get_embedding_provider
from smrti.core.atomspace import AtomSpace
from smrti.core.models import (
    INITIAL_CONFIDENCE,
    PERMANENT_PROBABILITY,
    Atom,
    AtomType,
    AttentionValue,
    EntityType,
    Evidence,
    EpochResult,
    RecallResult,
    TruthValue,
    Valence,
    atom_from_row,
)
from smrti.core.provenance import (
    ATOM_FORGOTTEN,
    ATOM_METADATA_JSON,
    SEVERE_RETAINED_SQL,
    SOURCE_AGENT,
    SOURCE_USER,
    VALENCE_STATED,
    valence_stated_sql,
)
from smrti.core.redact import mask_secrets
from smrti.core.tombstones import mark_statements, refuses
from smrti.decisions import DecisionEngine, get_decisions
from smrti.decisions.extraction import TONE_DECISION, judge_tone
from smrti.decisions.retrieval import make_judge
from smrti.extraction.sentiment import estimate_valence
from smrti.extraction.resolve import EntityResolver
from smrti.retrieval.fan_out import (
    boost_attention,
    find_warnings,
    rank_candidates,
    retrieve,
    superseded_claims,
)
from smrti.evolution.epoch import LeaseLost, empty_result, try_epoch
from smrti.evolution.forgetting import derived_only_from
from smrti.evolution.reinforcement import DEFAULT_WEIGHT as _REINFORCE_WEIGHT, reinforce_atoms
from smrti.personality.params import PersonalityProfile, load_preset, param_value
from smrti.spaces.set_ops import (
    space_overlap as _space_overlap,
    space_intersection as _space_intersection,
    space_difference as _space_difference,
    space_union as _space_union,
    space_symmetric_difference as _space_symmetric_difference,
)
from smrti.spaces.emergence import materialize_bridge as _materialize_bridge

logger = logging.getLogger(__name__)

# What forget() takes a query match to be. Forgetting is final, so a result
# is dropped only when it is about the query in its own right (an absolute
# cosine floor under which this encoder pairs unrelated sentences) and about
# it nearly as much as the best match is. Erring short costs a second call;
# erring long costs a memory nobody asked to lose.
FORGET_MIN_SIMILARITY = 0.35
FORGET_RELATIVE_MARGIN = 0.85

# Per-(tenant_id, space) locks so concurrent reflect() calls (background loop +
# REST /reflect) in one process wait for each other rather than find the space
# leased and skip; the epoch's lease keeps other processes out.
_reflect_locks: dict[tuple[str, str], threading.Lock] = {}
_reflect_locks_guard = threading.Lock()


def _get_reflect_lock(tenant_id: str, space: str) -> threading.Lock:
    key = (tenant_id, space)
    with _reflect_locks_guard:
        lock = _reflect_locks.get(key)
        if lock is None:
            lock = _reflect_locks[key] = threading.Lock()
    return lock


def _write_metadata(source: str, valence_stated: bool) -> dict:
    """Atom metadata for a caller-issued write.

    Only what is true is recorded: an absent source reads as the user, and an
    absent valence flag as estimated, so the common write stays an empty
    object exactly as earlier releases stored it.
    """
    metadata = {}
    if source == SOURCE_AGENT:
        metadata["source"] = SOURCE_AGENT
    if valence_stated:
        metadata[VALENCE_STATED] = True
    return metadata


class Smrti:
    def __init__(
        self,
        db_path: str = "~/.smrti/memory.db",
        personality: str = "balanced",
        tenant_id: str = "default",
        write_space: str = "default",
        read_spaces: list[str] | None = None,
        extractor=None,
        ignore_patterns: list[str] | None = None,
        temporal: bool = False,
        decisions: DecisionEngine | None = None,
    ) -> None:
        db_path = os.path.expanduser(db_path)
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.db = get_database(db_path)
        self.embed = get_embedding_provider()
        self.atomspace = AtomSpace(self.db, self.embed)
        self.tenant_id = tenant_id
        self.write_space = write_space
        # Copied, not aliased: the caller's list must not be able to change
        # this instance's read overlay after construction.
        self.read_spaces = (
            list(read_spaces) if read_spaces is not None else [write_space]
        )
        self.extractor = extractor
        # Resolving relative dates costs an NER pass per write, so the library
        # facade leaves it off and every server mode turns it on (see
        # SMRTI_TEMPORAL). A direct caller who wants it asks for it.
        self._temporal = temporal
        # The semantic decision engine (see ``smrti.decisions``): the shared
        # one built from the environment unless the caller hands in its own,
        # which tests and the bench do. Each task runs under the default its
        # measurement earned (see ``smrti.decisions.policies``), and the model
        # is loaded only when a task that is on first asks.
        self.decisions = decisions if decisions is not None else get_decisions()
        # Memory operations since the last consolidation. The reflect loop
        # reads it to skip a space nobody used: an epoch is a unit of the
        # agent's activity, not of the server's uptime.
        self._ops_since_reflect = 0
        try:
            self._ignore_re: list[re.Pattern] = [
                re.compile(p, re.MULTILINE) for p in (ignore_patterns or [])
            ]
        except re.error as exc:
            raise ValueError(f"SMRTI_IGNORE_PATTERNS contains an invalid regex: {exc}") from exc
        self._ensure_personality(personality)

    @property
    def ops_since_reflect(self) -> int:
        """Remember, believe, recall, reinforce and forget calls since the last epoch."""
        return self._ops_since_reflect

    def _note_activity(self) -> None:
        self._ops_since_reflect += 1

    def _ensure_personality(self, preset_name: str) -> None:
        existing = self.db.fetchone(
            "SELECT preset_name FROM personality WHERE tenant_id = ? AND space = ?",
            (self.tenant_id, self.write_space),
        )
        if existing:
            if existing["preset_name"] != preset_name and os.environ.get("SMRTI_PERSONALITY"):
                self.set_personality(preset_name)
            return
        if not existing:
            profile = load_preset(preset_name)
            self.db.execute(
                """
                INSERT OR IGNORE INTO personality (
                    tenant_id, space, confidence_decay_rate, confidence_update_lr,
                    min_confidence_to_surface, sti_decay_rate, sti_boost_on_access,
                    sti_propagation_factor, lti_promotion_threshold, lti_decay_rate,
                    agent_source_trust, valence_weight,
                    valence_propagation, mood_inertia, w_similarity, w_sti, w_confidence,
                    w_lti, w_valence, preset_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.tenant_id,
                    self.write_space,
                    profile.confidence_decay_rate,
                    profile.confidence_update_lr,
                    profile.min_confidence_to_surface,
                    profile.sti_decay_rate,
                    profile.sti_boost_on_access,
                    profile.sti_propagation_factor,
                    profile.lti_promotion_threshold,
                    profile.lti_decay_rate,
                    profile.agent_source_trust,
                    profile.valence_weight,
                    profile.valence_propagation,
                    profile.mood_inertia,
                    profile.w_similarity,
                    profile.w_sti,
                    profile.w_confidence,
                    profile.w_lti,
                    profile.w_valence,
                    preset_name,
                ),
            )
            # If explicitly configured, win the race: force-update even if INSERT was ignored
            if os.environ.get("SMRTI_PERSONALITY"):
                self.set_personality(preset_name)

    def is_ignored(self, content: str) -> bool:
        return bool(self._ignore_re) and any(rx.search(content) for rx in self._ignore_re)

    def remember(
        self,
        content: str,
        type: str = "episode",
        probability: float = 0.8,
        valence: float | None = None,
        intensity: float | None = None,
        metadata: dict | None = None,
    ) -> str:
        """Store *content* as an atom of the given type.

        ``type="belief"`` is handed to :meth:`believe`, so a belief is the same
        atom whichever door it came through — born unsure, or born certain
        when asserted at ``PERMANENT_PROBABILITY``. It used to be a different
        one: confidence 0.5 and no permanence, depending on which method the
        caller happened to pick.

        ``intensity`` is how strongly the tone is felt, independent of its
        sign; left unset it is ``|valence|``, which is all the engine can read
        from a bare number.

        Credentials are masked first (:func:`smrti.core.redact.mask_secrets`),
        so no form of the text that is stored, embedded or read by a model
        holds one. Returns the atom id, or "" when nothing was stored: the
        content matches an ignore pattern, or an agent is repeating what was
        forgotten here (:mod:`smrti.core.tombstones`).
        """
        if self.is_ignored(content):
            return ""
        if type == "belief":
            meta = dict(metadata or {})
            return self.believe(
                content,
                probability,
                valence=valence,
                intensity=intensity,
                source=meta.get("source", SOURCE_USER),
                metadata=meta,
            )
        return self._store(content, type, probability, valence, intensity, metadata)[0]

    def remember_once(
        self,
        content: str,
        probability: float = 0.8,
        valence: float | None = None,
        intensity: float | None = None,
        metadata: dict | None = None,
    ) -> tuple[str, bool]:
        """Store *content* as an episode unless the write space already
        remembers one with exactly this text.

        Returns the episode's id and whether this call created it, so a caller
        knows whether there is anything new to extract. For a client that
        sends whole conversations or scheduled prompts, where the same words
        arrive again and say nothing new; ``("", False)`` when
        :meth:`remember` would have stored nothing.
        """
        if self.is_ignored(content):
            return "", False
        return self._store(
            content, "episode", probability, valence, intensity, metadata, once=True
        )

    def _store(
        self,
        content: str,
        type: str,
        probability: float,
        valence: float | None,
        intensity: float | None,
        metadata: dict | None,
        once: bool = False,
    ) -> tuple[str, bool]:
        self._note_activity()
        source = (metadata or {}).get("source", SOURCE_USER)
        content, temporal = self._resolve_deixis(mask_secrets(content))
        if once and (stored := self._stored_episode(content, stated=valence is not None)):
            return stored, False
        if refuses(self.db, content, self.tenant_id, self.write_space, source):
            return "", False
        valence, stated, tone = self._resolve_valence(content, valence, source=source, kind=type)
        atom = Atom(
            type=AtomType(type),
            label=content[:100],
            content=content,
            truth=TruthValue(
                probability=probability,
                confidence=INITIAL_CONFIDENCE.get(type, INITIAL_CONFIDENCE["episode"]),
            ),
            valence=Valence(
                valence=valence, intensity=self._resolve_intensity(valence, intensity)
            ),
            tenant_id=self.tenant_id,
            space=self.write_space,
            metadata=self._with_temporal(
                {**_write_metadata("", stated), **tone, **(metadata or {})}, temporal
            ),
        )
        return self.atomspace.add_atom(atom), True

    def _stored_episode(self, content: str, stated: bool) -> str | None:
        """The id of an episode in the write space with exactly this text.

        Only one that can still surface: an agent's episode decays under the
        floor before it is pruned, and answering with that copy would lose the
        repeat. And with a *stated* tone, only one whose tone was stated too:
        the tone is what the caller is reporting, and a warning about words
        already stored would otherwise be dropped.
        """
        row = self.db.fetchone(
            f"""SELECT id FROM atoms
                WHERE tenant_id = ? AND space = ? AND type = 'episode'
                  AND content_hash = ? AND NOT {ATOM_FORGOTTEN}
                  AND (confidence >= ? OR {SEVERE_RETAINED_SQL})
                  AND (NOT ? OR {valence_stated_sql()})""",
            (
                self.tenant_id, self.write_space,
                hashlib.sha256(content.encode()).hexdigest(),
                self._surfacing_floor(), stated,
            ),
        )
        return row["id"] if row else None

    def _resolve_deixis(self, content: str) -> tuple[str, list[dict]]:
        """Annotate relative dates in *content* and return what they resolved to.

        Runs before the text is embedded and before the valence estimate, so
        the resolved date is part of what the atom stores and what any search
        of it matches. The resolutions are also returned so they can be filed
        in ``metadata.$.temporal``, the one place recall renders dates from;
        the extraction model adds to that list later, never replaces it. Off
        unless the caller asked for it, and never fatal: text nothing could
        resolve is stored exactly as written.
        """
        if not self._temporal:
            return content, []
        from smrti.extraction.temporal import resolve

        return resolve(content)

    @staticmethod
    def _with_temporal(metadata: dict, temporal: list[dict]) -> dict:
        if temporal and "temporal" not in metadata:
            metadata["temporal"] = temporal
        return metadata

    def _resolve_valence(
        self, content: str, valence: float | None, *, source: str, kind: str
    ) -> tuple[float, bool, dict]:
        """Return the atom's tone, whether the caller was the one who set it,
        and the metadata the tone decision left, if it changed anything.

        Estimation lives here rather than in each caller so the answer to "did
        someone report this, or did a model read the mood of the words?" is
        decided once. Only the first can become a behavioral constraint at
        recall, and a caller that had to remember to say so would forget.

        An estimate is then put to the ``tone`` decision task: the estimator
        scores the mood of the words, and a curt request or an apology reads
        as negative as the failure it is about, so a confident verdict that
        the tone is the speaker's damps it (see
        :func:`smrti.decisions.extraction.judge_tone`). A stated valence is
        never questioned — the caller made a report, and the report stands.
        """
        if valence is not None:
            return valence, True, {}
        estimate = estimate_valence(content, self.embed)
        verdict = judge_tone(
            self.decisions, text=content, estimate=estimate, source=source, kind=kind,
            tenant_id=self.tenant_id, space=self.write_space,
        )
        if verdict is None or not verdict.damped:
            return estimate, False, {}
        return verdict.valence, False, {
            TONE_DECISION: {
                "estimate": round(estimate, 3),
                "label": verdict.label,
                "confidence": round(verdict.confidence, 4),
            }
        }

    @staticmethod
    def _resolve_intensity(valence: float, intensity: float | None) -> float:
        """How strongly the tone is felt: the caller's number, else ``|valence|``.

        The two are separate dimensions in the model — a mild dislike and a
        line never to cross can share a sign — but only a caller can tell
        them apart, and one that says nothing gets the magnitude of the tone.
        """
        if intensity is None:
            return abs(valence)
        return max(0.0, min(1.0, float(intensity)))

    def _surfacing_floor(self) -> float:
        row = self.db.fetchone(
            "SELECT min_confidence_to_surface AS f FROM personality WHERE tenant_id = ? AND space = ?",
            (self.tenant_id, self.write_space),
        )
        return param_value("min_confidence_to_surface", row["f"] if row else None, 0.1)

    def recall(
        self,
        query: str,
        top_k: int = 10,
        min_confidence: float | None = None,
        read_spaces: list[str] | None = None,
        boost: bool = True,
        rerank: bool = True,
    ) -> list:
        """Recall memories relevant to *query*, most salient first.

        ``min_confidence`` left unset means the personality's
        ``min_confidence_to_surface``: the floor the preset promises is the
        floor a caller gets. ``boost=False`` reads without raising the
        attention of what came back. ``rerank=False`` skips the evidence
        judgement even when the ``rerank`` decision task is on — for a
        caller that retrieves in order to forget, or to feed a reranker of
        its own (see :meth:`attend` for the boost it then owes).
        """
        self._note_activity()
        spaces = read_spaces if read_spaces is not None else self.read_spaces
        judge = make_judge(self.decisions, self.tenant_id, self.write_space) if rerank else None
        return retrieve(
            query,
            self.tenant_id,
            spaces,
            self.db,
            self.embed,
            write_space=self.write_space,
            top_k=top_k,
            min_confidence=min_confidence,
            boost=boost,
            judge=judge,
        )

    def find_warnings(
        self, query: str, limit: int = 3, read_spaces: list[str] | None = None
    ) -> list:
        """The stated warnings in the read spaces that bear on *query*, most
        similar first.

        Found apart from :meth:`recall`'s candidate pool and its ``top_k``: a
        warning outranked by seventy more similar memories, or cut by a small
        ``top_k``, is still the memory the agent must not act against, so a
        caller that injects memories asks for these separately and keeps them
        outside its budget. Reads only; no access boost.
        """
        spaces = read_spaces if read_spaces is not None else self.read_spaces
        return find_warnings(query, self.tenant_id, spaces, self.db, self.embed, limit=limit)

    def superseded_claims(
        self, atom_ids: list[str], read_spaces: list[str] | None = None, limit: int = 3
    ) -> dict:
        """The claims a later one replaced about each of *atom_ids* — "lives
        in Berlin", now "lives in Paris" — keyed by the atom. Recall never
        returns claim edges, so this is how a caller learns that what a
        recalled memory names is no longer current."""
        spaces = read_spaces if read_spaces is not None else self.read_spaces
        return superseded_claims(list(atom_ids), self.tenant_id, spaces, self.db, limit=limit)

    def attend(self, atom_ids: list[str]) -> int:
        """Give these memories the access boost, as if recall had returned them.

        The other half of ``recall(boost=False)``: a caller that takes a
        wide candidate set, reranks it itself and keeps a few boosts the
        few it read here, so the attention weights record what was used
        and not what was considered. Only atoms in the write space move.
        This is attention, not evidence — :meth:`reinforce` is the report
        that a memory turned out to be true, and the two are not
        interchangeable. Returns how many ids were boosted.
        """
        self._note_activity()
        row = self.db.fetchone(
            "SELECT sti_boost_on_access AS b FROM personality WHERE tenant_id = ? AND space = ?",
            (self.tenant_id, self.write_space),
        )
        sti_boost = param_value("sti_boost_on_access", row["b"] if row else None, 0.5)
        return boost_attention(self.db, list(atom_ids), self.tenant_id, self.write_space, sti_boost)

    def believe(
        self,
        statement: str,
        probability: float,
        evidence: str = None,
        valence: float | None = None,
        intensity: float | None = None,
        source: str = "user",
        metadata: dict | None = None,
    ) -> str:
        """Assert a probabilistic fact.

        ``evidence`` is why the caller believes it. It is recorded on the
        evidence row, so the log holds the observation and not only the fact
        that one was made, and the atom's provenance can be listed later
        through :meth:`evidence`. Credentials are masked in both, and "" is
        returned when *source* is an agent repeating what was forgotten here.
        """
        self._note_activity()
        statement, temporal = self._resolve_deixis(mask_secrets(statement))
        if refuses(self.db, statement, self.tenant_id, self.write_space, source):
            return ""
        # A permanent assertion is born certain. Starting it at the ordinary
        # belief confidence leaves a fact the caller stated as settled ranked
        # below the conversational froth stored beside it, which reads to the
        # caller as never having stored it at all.
        confidence = (
            probability
            if probability >= PERMANENT_PROBABILITY
            else INITIAL_CONFIDENCE["belief"]
        )
        valence, stated, tone = self._resolve_valence(
            statement, valence, source=source, kind=AtomType.BELIEF.value
        )
        atom = Atom(
            type=AtomType.BELIEF,
            label=statement[:100],
            content=statement,
            truth=TruthValue(probability=probability, confidence=confidence),
            valence=Valence(
                valence=valence, intensity=self._resolve_intensity(valence, intensity)
            ),
            tenant_id=self.tenant_id,
            space=self.write_space,
            metadata=self._with_temporal(
                {**_write_metadata(source, stated), **tone, **(metadata or {})}, temporal
            ),
        )
        atom_id = self.atomspace.add_atom(atom)
        if evidence:
            # The row records why, at no weight: the assertion it explains is
            # already the atom's truth value, and filing it at full weight
            # counted the one observation twice — giving a reason raised a
            # new belief's confidence from 0.3 to 0.42 at the next epoch.
            ev = Evidence(
                atom_id=atom_id,
                observed_probability=probability,
                weight=0.0,
                text=mask_secrets(evidence),
                source=source,
                tenant_id=self.tenant_id,
                space=self.write_space,
            )
            self.atomspace.add_evidence(ev)
        return atom_id

    def evidence(self, atom_id: str) -> list[Evidence]:
        """Every observation filed against an atom in the write space, oldest first."""
        return self.atomspace.get_evidence(atom_id, self.tenant_id, self.write_space)

    def reinforce(
        self, atom_ids: list[str], weight: float = _REINFORCE_WEIGHT
    ) -> dict:
        """Record that these memories were used, as evidence for their truth.

        The caller decides what "used" means — a cheap proxy is that
        distinctive words from a recalled atom turned up in the reply it
        informed. The engine trusts the report the way it trusts any other
        evidence, and no further: the weight is small, the update converges,
        and each atom banks at most a few reports per consolidation.

        Returns the ids that took the evidence and, for each one that did
        not, why — unknown in this space, deliberately forgotten, or already
        capped this epoch.
        """
        self._note_activity()
        return reinforce_atoms(
            atom_ids, self.tenant_id, self.write_space, self.db, weight
        )

    def reflect(self) -> EpochResult:
        """Consolidate the write space once.

        Another process consolidating the same space holds its lease, and then
        this call changes nothing and returns an empty result; one that takes
        the space over mid-epoch ends this run the same way. The activity
        count is kept in both cases, so the reflect loop tries again next
        interval; it is reset only when an epoch ran to the end.
        """
        with _get_reflect_lock(self.tenant_id, self.write_space):
            try:
                result = try_epoch(self.tenant_id, self.write_space, self.db, self.embed)
            except LeaseLost:
                # Another process took the space over mid-epoch: its run does
                # the work, and what this one wrote before the takeover stands.
                logger.warning("epoch on %s/%s was taken over by another process",
                               self.tenant_id, self.write_space)
                return empty_result()
            if result is None:
                return empty_result()
            self._ops_since_reflect = 0
            return result

    def forget(
        self,
        query: str | None = None,
        top_k: int = 5,
        *,
        atom_ids: list[str] | None = None,
        min_similarity: float = FORGET_MIN_SIMILARITY,
        cascade: bool = False,
    ) -> list[str]:
        """Stop the memories matching *query*, or exactly *atom_ids*, from surfacing.

        Four things happen to each match in the write space. Its confidence
        is sunk below the surfacing floor, so no floor a caller might pass
        finds it. It is stamped ``$.forgotten``, which excludes it from every
        recall outright, keeps the epoch from lifting it back (a drowned
        permanent belief is normally restored to its asserted confidence),
        keeps reinforcement, pending evidence, propagation and association
        discovery from lifting or relinking it, and drops the long-term
        floors that exempt user testimony from pruning — so the next
        consolidation may remove it. Its attention is zeroed and the
        evidence still pending against it is retired unapplied: either one
        would otherwise lift it back over the floor or spend expansion budget
        on it before the pruner got to it. Its rows in the vector and lexical
        indexes are removed too: a forgotten atom is never a candidate, so
        leaving it in the indexes only let it take a slot in every bounded
        probe from a memory that could surface. And nothing else: the
        retrieval that finds the matches runs without the access boost,
        because forgetting a memory must not make it more prominent, which
        is what it did when this method called the ordinary recall.

        ``cascade=True`` also forgets what extraction derived from the
        forgotten episodes and from nothing still remembered — see
        :mod:`smrti.evolution.forgetting`. Left off, the concepts and claims an
        episode gave rise to stay: they are other atoms, and may be facts the
        caller still holds.

        Forgetting is final, so a query match has to be a match. ``top_k``
        is an upper bound, not a quota: a recall always returns its nearest
        candidates however far they are, and forgetting all of them took
        whatever else happened to be in the space along with the memory
        asked about. A result is forgotten only when its similarity to the
        query is at least ``min_similarity`` and within
        ``FORGET_RELATIVE_MARGIN`` of the best match's — what is clearly less
        about the query than the best match is left alone. A caller that
        wants a particular set gone passes ``atom_ids`` instead (say, the
        ids of a recall it has inspected); only ids in the write space are
        touched. Returns the labels of what was forgotten.
        """
        if atom_ids is not None:
            self._note_activity()
            ids = list(dict.fromkeys(atom_ids))
            if not ids:
                return []
            placeholders = ", ".join("?" for _ in ids)
            rows = self.db.fetchall(
                f"""SELECT id, label FROM atoms
                    WHERE id IN ({placeholders}) AND tenant_id = ? AND space = ?""",
                (*ids, self.tenant_id, self.write_space),
            )
            by_id = {row["id"]: row["label"] for row in rows}
            return self._forget([(i, by_id[i]) for i in ids if i in by_id], cascade)

        if not query or not query.strip():
            raise ValueError("forget() needs a non-empty query or atom_ids")
        self._note_activity()
        # Ranked on similarity alone: standing says how much the graph
        # trusts a memory, not whether it is the one being named. Echoes are
        # kept, since quoting a memory is how one names it, and no judge,
        # diversity cap or access boost runs.
        candidates, _, _ = rank_candidates(
            query, self.tenant_id, self.read_spaces, self.db, self.embed,
            self.write_space, damp_echoes=False,
        )
        local = sorted(
            (r for r in candidates if r.atom.space == self.write_space),
            key=lambda r: r.similarity, reverse=True,
        )[:top_k]
        if not local:
            return []
        line = max(min_similarity, local[0].similarity * FORGET_RELATIVE_MARGIN)
        return self._forget(
            [(r.atom.id, r.atom.label) for r in local if r.similarity >= line], cascade
        )

    def _forget(self, matches: list[tuple[str, str]], cascade: bool) -> list[str]:
        """Sink and stamp *matches* and, with *cascade*, what only they gave
        rise to — decided first, then written in one transaction, so a forget
        never lands half done."""
        if not matches:
            return []
        concepts, claims = (
            derived_only_from([atom_id for atom_id, _ in matches], self.tenant_id, self.write_space, self.db)
            if cascade
            else ([], [])
        )
        # Built before the transaction: they read the surfacing floor and the
        # texts, and a read inside the write transaction waits on its own lock
        # in memory.
        statements = self._sink_statements(matches + concepts) + mark_statements(
            self._stated_texts(matches + concepts + claims), self.tenant_id, self.write_space
        )
        with self.db.transaction() as conn:
            for statement, params in statements:
                conn.execute(statement, params)
            # A claim edge is deleted rather than stamped: the readers that
            # render an entity's facts test the atoms an edge joins, not the
            # edge, so a stamped claim between two live atoms would still be
            # stated as fact.
            if claims:
                self.db.delete_atoms_in(conn, [atom_id for atom_id, _ in claims], self.tenant_id)
        return (
            [label for _, label in matches]
            + [label for _, label in claims]
            + [label for _, label in concepts]
        )

    def _stated_texts(self, atoms: list[tuple[str, str]]) -> list[str]:
        """What each ``(id, label)`` states: its text, or a claim edge's subject,
        predicate and object. An extracted entity states nothing — its name
        is as free to be mentioned after a forget as before."""
        texts: list[str] = []
        for start in range(0, len(atoms), 400):
            chunk = [atom_id for atom_id, _ in atoms[start : start + 400]]
            texts += [
                row["text"]
                for row in self.db.fetchall(
                    f"""SELECT COALESCE(s.label || ' ' || a.relation || ' ' || t.label,
                                        a.content, a.label) AS text
                        FROM atoms a
                        LEFT JOIN atoms s ON s.id = a.source_id
                        LEFT JOIN atoms t ON t.id = a.target_id
                        WHERE a.id IN ({", ".join("?" for _ in chunk)})
                          AND NOT (a.type = 'concept' AND a.content IS NULL)""",
                    tuple(chunk),
                )
            ]
        return texts

    def _sink_statements(self, matches: list[tuple[str, str]]) -> list[tuple]:
        """Sink, stamp and unindex each ``(id, label)`` in the write space, zero
        its attention and retire its pending evidence. Chunked: SQLite before
        3.32 binds at most 999 variables per statement."""
        # Below the floor by a margin, never merely at it: the decay floor
        # holds an atom that is still at or above the line.
        sunk_to = self._surfacing_floor() * 0.5
        ids = [atom_id for atom_id, _ in matches]
        statements: list[tuple] = []
        for start in range(0, len(ids), 400):
            chunk = ids[start : start + 400]
            ph = ", ".join("?" for _ in chunk)
            statements += [
                (
                    f"""UPDATE atoms SET
                            confidence = MIN(confidence * 0.3, ?),
                            sti = 0.0,
                            metadata = json_set({ATOM_METADATA_JSON},
                                                '$.forgotten', json('true')),
                            updated_at = datetime('now')
                        WHERE id IN ({ph}) AND tenant_id = ? AND space = ?""",
                    (sunk_to, *chunk, self.tenant_id, self.write_space),
                ),
                (
                    f"""UPDATE evidence SET processed = 1
                        WHERE atom_id IN ({ph}) AND tenant_id = ? AND processed = 0""",
                    (*chunk, self.tenant_id),
                ),
                *vec_delete(chunk),
                *fts_delete(self.db, chunk),
            ]
        return statements

    def set_personality(self, preset_name: str) -> None:
        profile = load_preset(preset_name)
        self.set_personality_profile(profile, preset_name)

    def set_personality_profile(self, profile: PersonalityProfile, preset_name: str = "custom") -> None:
        """Apply an arbitrary PersonalityProfile to this space's personality row."""
        self.db.execute(
            """
            UPDATE personality SET
                confidence_decay_rate=?, confidence_update_lr=?, min_confidence_to_surface=?,
                sti_decay_rate=?, sti_boost_on_access=?, sti_propagation_factor=?,
                lti_promotion_threshold=?, lti_decay_rate=?, agent_source_trust=?,
                valence_weight=?, valence_propagation=?,
                mood_inertia=?, w_similarity=?, w_sti=?, w_confidence=?, w_lti=?, w_valence=?,
                preset_name=?
            WHERE tenant_id=? AND space=?
            """,
            (
                profile.confidence_decay_rate,
                profile.confidence_update_lr,
                profile.min_confidence_to_surface,
                profile.sti_decay_rate,
                profile.sti_boost_on_access,
                profile.sti_propagation_factor,
                profile.lti_promotion_threshold,
                profile.lti_decay_rate,
                profile.agent_source_trust,
                profile.valence_weight,
                profile.valence_propagation,
                profile.mood_inertia,
                profile.w_similarity,
                profile.w_sti,
                profile.w_confidence,
                profile.w_lti,
                profile.w_valence,
                preset_name,
                self.tenant_id,
                self.write_space,
            ),
        )

    def status(self) -> dict:
        total = self.db.fetchone(
            "SELECT COUNT(*) as n FROM atoms WHERE tenant_id=? AND space=?",
            (self.tenant_id, self.write_space),
        )
        by_type = self.db.fetchall(
            "SELECT type, COUNT(*) as n FROM atoms WHERE tenant_id=? AND space=? GROUP BY type",
            (self.tenant_id, self.write_space),
        )
        personality = self.db.fetchone(
            "SELECT * FROM personality WHERE tenant_id=? AND space=?",
            (self.tenant_id, self.write_space),
        )
        return {
            "total_atoms": total["n"] if total else 0,
            "by_type": {row["type"]: row["n"] for row in by_type},
            "personality": dict(personality) if personality else {},
        }

    def clear_space(self) -> int:
        """Hard-delete all atoms, evidence, aliases and forget marks in write_space.
        Returns deleted atom count."""
        # Rows outside this space can still reference its atoms — a bridge
        # space links back to both parents — and the cascade that handles
        # them lives with the pruner's, in ``AtomSpace.delete_atoms``. It stays
        # inside this tenant: another tenant can never hold a reference.
        # Every atom goes through it, including one a concurrent writer added
        # after the ids were read: a bare DELETE swept those up without their
        # vectors, index rows or edges.
        count = 0
        while True:
            ids = [
                row["id"]
                for row in self.db.fetchall(
                    "SELECT id FROM atoms WHERE tenant_id=? AND space=?",
                    (self.tenant_id, self.write_space),
                )
            ]
            if not ids:
                break
            self.atomspace.delete_atoms(ids, self.tenant_id)
            count += len(ids)

        # Rows filed against the space rather than against a surviving atom
        # still need sweeping.
        self.db.execute(
            "DELETE FROM evidence WHERE tenant_id=? AND space=?",
            (self.tenant_id, self.write_space),
        )
        self.db.execute(
            "DELETE FROM aliases WHERE tenant_id=? AND space=?",
            (self.tenant_id, self.write_space),
        )
        self.db.execute(
            "DELETE FROM forgotten_texts WHERE tenant_id=? AND space=?",
            (self.tenant_id, self.write_space),
        )
        return count

    # ── Space set theory ──────────────────────────────────────────────

    def space_overlap(self, other_space: str, threshold: float = 0.85):
        """Compute overlap (Jaccard + matched pairs) between write_space and another space."""
        return _space_overlap(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)

    def space_intersection(self, other_space: str, threshold: float = 0.85):
        """Return atoms that exist in both write_space and other_space."""
        return _space_intersection(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)

    def space_difference(self, other_space: str, threshold: float = 0.85):
        """Return atoms in write_space that have no match in other_space."""
        return _space_difference(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)

    def space_union(self, other_space: str, threshold: float = 0.85):
        """Return deduplicated union of atoms from write_space and other_space."""
        return _space_union(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)

    def space_symmetric_difference(self, other_space: str, threshold: float = 0.85):
        """Return atoms that are in one space but not the other."""
        return _space_symmetric_difference(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)

    def materialize_bridge(self, other_space: str, threshold: float = 0.85, min_jaccard: float = 0.1) -> int:
        """Compute overlap and materialize a bridge space if Jaccard >= min_jaccard.

        Returns the number of bridge atoms created.
        """
        overlap = _space_overlap(self.tenant_id, self.write_space, other_space, self.db, threshold, self.embed)
        return _materialize_bridge(overlap, self.tenant_id, self.db, self.embed, self.atomspace, min_jaccard)

    def list_spaces(self) -> list[str]:
        """Return all spaces for this tenant."""
        rows = self.db.fetchall(
            "SELECT DISTINCT space FROM atoms WHERE tenant_id = ? ORDER BY space",
            (self.tenant_id,),
        )
        return [r["space"] for r in rows]

    def close(self) -> None:
        pass  # db is registry-owned; lifetime is process-scoped
