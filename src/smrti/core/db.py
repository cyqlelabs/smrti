from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import sqlite3
import struct
import threading
from contextlib import contextmanager
from typing import Any

import sqlite_vec

from smrti.core.embed import ONE_WINDOW_CHARS
from smrti.core.models import STRUCTURAL_RELATIONS
from smrti.core.provenance import ATOM_FORGOTTEN, CRITICAL_WARNING_SQL
from smrti.retrieval.text import lexical_text

logger = logging.getLogger(__name__)

_registry: dict[str, "Database"] = {}
_registry_lock = threading.Lock()


def _resolve_path(db_path: str) -> str:
    """Normalize a db path so aliases of the same file share one registry entry."""
    if db_path == ":memory:":
        return db_path
    return os.path.realpath(os.path.expanduser(db_path))


def get_database(db_path: str) -> "Database":
    """Return a shared Database for db_path, creating it on first call."""
    resolved = _resolve_path(db_path)
    with _registry_lock:
        if resolved not in _registry:
            db = Database(resolved)
            db.initialize()
            _registry[resolved] = db
        return _registry[resolved]


def close_database(db_path: str) -> None:
    """Close and evict a database from the registry. Safe to call even if not registered."""
    resolved = _resolve_path(db_path)
    with _registry_lock:
        db = _registry.pop(resolved, None)
    if db is not None:
        db.close()


def clear_registry() -> None:
    """Close all databases and empty the registry. Intended for test teardown."""
    with _registry_lock:
        entries = list(_registry.items())
        _registry.clear()
    for _, db in entries:
        db.close()


_VEC_SCHEMA_SQL = """CREATE VIRTUAL TABLE IF NOT EXISTS vec_atoms USING vec0(
    atom_id     TEXT,
    embedding   float[384] distance_metric=cosine,
    tenant_id   TEXT partition key,
    space       TEXT partition key,
    +label      TEXT
)"""

# The windows of a text longer than the encoder reads, after its first: the
# opening's vector is the atom's row in ``vec_atoms``, and everything that
# wants one vector per atom reads only that. ``atom_windows`` says whose each
# is, since a vec0 table can be searched by rowid alone, and deleting a row
# there deletes the vector.
_WINDOWS_SCHEMA_SQL = """CREATE VIRTUAL TABLE IF NOT EXISTS vec_windows USING vec0(
    embedding   float[384] distance_metric=cosine,
    tenant_id   TEXT partition key,
    space       TEXT partition key
);
CREATE TABLE IF NOT EXISTS atom_windows (id INTEGER PRIMARY KEY, atom_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_atom_windows_atom ON atom_windows(atom_id)"""

# A trigger, because vec0 answers ``rowid IN (...)`` with a scan of every
# vector: deleting one atom's windows that way took 23 ms at 57,000 windows,
# and row by row it takes 0.03. Temporary, on the one connection that writes:
# kept in the file it would name a module that a connection without
# sqlite-vec cannot load, and every ALTER TABLE there would fail on it.
_WINDOWS_TRIGGER_SQL = """CREATE TEMP TRIGGER atom_windows_delete
AFTER DELETE ON main.atom_windows BEGIN DELETE FROM vec_windows WHERE rowid = OLD.id; END"""

# Lexical half of retrieval. Embedding distance answers "is this about the same
# thing"; it does not answer "does this text contain this word", and the two
# fail apart: a belief stored in one language scores well below a same-language
# pair against the query that asks for it, even when both hold the same proper
# nouns. BM25 over the raw text finds those in any language, so recall runs
# both and fuses the ranked lists.
#
# ``remove_diacritics 2`` folds accents, so "Nicolás" is reachable by typing
# "Nicolas". The table is standalone rather than external-content: atoms are
# written through INSERT OR REPLACE, which does not fire delete triggers unless
# recursive triggers are on, so a trigger-maintained index would silently
# accumulate a second row per rewritten atom.
_FTS_SCHEMA_SQL = """CREATE VIRTUAL TABLE IF NOT EXISTS atoms_fts USING fts5(
    atom_id UNINDEXED,
    label,
    content,
    tokenize='unicode61 remove_diacritics 2'
)"""


# What the index rows hold. Version 2 writes unspaced-script runs (Chinese,
# Japanese) as space-separated bigrams, see ``retrieval.text.lexical_text``;
# an index written in another format is rebuilt on open.
_FTS_FORMAT = "2"

# What the vectors encode. Version 2 embeds an episode's or belief's text
# once, where version 1 embedded its label (the first hundred characters)
# and then the whole content, so the opening of every such atom twice
# (``atomspace.embedding_text``). The two vectors of one atom sit at a median
# 0.96 cosine and 0.87 at the fifth percentile, too far apart to mix in one
# index. Version 3 adds the windows of a long text, which earlier versions
# never embedded. Re-embedding a whole file on open would stall it for
# minutes, so a file written in an older version gets a progress key per
# space that holds atoms either change reaches (``reembed_key``), and each
# epoch of the space re-embeds the next batch of them until the key is gone.
_VECTOR_FORMAT = "3"

# Those atoms: a label that is a prefix of the content, or a long content.
REEMBED_CANDIDATE_SQL = f"""type != 'relation' AND length(content) > 0
    AND (substr(content, 1, length(label)) = label OR length(content) > {ONE_WINDOW_CHARS})
    AND NOT {ATOM_FORGOTTEN}"""


def reembed_key(tenant_id: str, space: str) -> str:
    """The ``smrti_meta`` key holding a space's re-embedding progress: the id
    of the last atom re-embedded, in id order, or '' before the first."""
    return f"vector_reembed {json.dumps([tenant_id, space])}"


def stable_rowid(atom_id: str) -> int:
    """The rowid an atom's index rows are filed under, in both index tables.

    Neither virtual table can be searched by ``atom_id``: FTS5 has no
    secondary index, and a vec0 table answers ``WHERE atom_id = ?`` with a
    full scan of every vector in the database — 86ms at twenty thousand
    atoms, on a query ``add_atom`` runs on every single write. Deriving the
    rowid from the atom id makes the existence check, the delete and the
    insert integer-key lookups instead, so write cost stops growing with the
    size of the graph.

    56 bits of SHA-256: two atoms colliding would cost one of them its index
    entry, at a probability no graph this side of 10^8 atoms will meet.
    """
    return int.from_bytes(hashlib.sha256(atom_id.encode()).digest()[:7], "big")


def fts_write(db: "Database", atom_id: str, label: str, content: str | None) -> list[tuple]:
    """Statements that put an atom's current text in the lexical index.

    Empty on a build with no FTS5, where the table does not exist: every
    caller folds these into a batch, and one statement against a missing
    table would fail the whole write.
    """
    if not db.fts_enabled:
        return []
    rowid = stable_rowid(atom_id)
    return [
        ("DELETE FROM atoms_fts WHERE rowid = ?", (rowid,)),
        (
            "INSERT INTO atoms_fts (rowid, atom_id, label, content) VALUES (?, ?, ?, ?)",
            (rowid, atom_id, lexical_text(label), lexical_text(content or "")),
        ),
    ]


def fts_delete(db: "Database", atom_ids: list[str]) -> list[tuple]:
    """Statements removing atoms from the lexical index."""
    if not db.fts_enabled or not atom_ids:
        return []
    ph = ",".join("?" * len(atom_ids))
    return [
        (
            f"DELETE FROM atoms_fts WHERE rowid IN ({ph})",
            tuple(stable_rowid(a) for a in atom_ids),
        )
    ]


VEC_INSERT_SQL = (
    "INSERT INTO vec_atoms (rowid, atom_id, embedding, tenant_id, space, label) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)


def vec_insert(
    atom_id: str, vectors: list[list[float]], tenant_id: str, space: str, label: str
) -> list[tuple]:
    """The statements that file an atom's vectors: the first under its stable
    rowid, and each later one as a window."""
    opening, *later = (struct.pack(f"{len(vector)}f", *vector) for vector in vectors)
    statements = [
        (VEC_INSERT_SQL, (stable_rowid(atom_id), atom_id, opening, tenant_id, space, label))
    ]
    for n, window in enumerate(later, start=1):
        rowid = stable_rowid(f"{atom_id} {n}")
        statements += [
            ("INSERT INTO atom_windows (id, atom_id) VALUES (?, ?)", (rowid, atom_id)),
            (
                "INSERT INTO vec_windows (rowid, embedding, tenant_id, space) VALUES (?, ?, ?, ?)",
                (rowid, window, tenant_id, space),
            ),
        ]
    return statements


def vec_delete(atom_ids: list[str]) -> list[tuple]:
    """Statements removing atoms, and their windows, from the vector index."""
    if not atom_ids:
        return []
    ph = ",".join("?" * len(atom_ids))
    return [
        (
            f"DELETE FROM vec_atoms WHERE rowid IN ({ph})",
            tuple(stable_rowid(a) for a in atom_ids),
        ),
        (f"DELETE FROM atom_windows WHERE atom_id IN ({ph})", tuple(atom_ids)),
    ]


# Chunk size for generated ``IN (...)`` lists, well under SQLite's variable
# limit on spaces holding tens of thousands of atoms.
_ID_CHUNK = 400


def _chunks(ids: list[str]):
    for start in range(0, len(ids), _ID_CHUNK):
        yield ids[start : start + _ID_CHUNK]


_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS atoms (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL,
    label       TEXT NOT NULL,
    content     TEXT,
    probability REAL DEFAULT 0.5,
    confidence  REAL DEFAULT 0.0,
    sti         REAL DEFAULT 0.0,
    lti         REAL DEFAULT 0.0,
    valence     REAL DEFAULT 0.0,
    intensity   REAL DEFAULT 0.0,
    intrinsic_valence   REAL,
    intrinsic_intensity REAL,
    source_id   TEXT REFERENCES atoms(id),
    target_id   TEXT REFERENCES atoms(id),
    relation    TEXT,
    tenant_id   TEXT NOT NULL,
    space       TEXT NOT NULL,
    created_at  TEXT DEFAULT (datetime('now')),
    updated_at  TEXT DEFAULT (datetime('now')),
    metadata    TEXT DEFAULT '{{}}',
    entity_type TEXT,
    content_hash TEXT
);

CREATE INDEX IF NOT EXISTS idx_atoms_type ON atoms(type);
CREATE INDEX IF NOT EXISTS idx_atoms_tenant_space ON atoms(tenant_id, space);
CREATE INDEX IF NOT EXISTS idx_atoms_entity_type ON atoms(entity_type);
CREATE INDEX IF NOT EXISTS idx_atoms_source ON atoms(source_id);
CREATE INDEX IF NOT EXISTS idx_atoms_target ON atoms(target_id);
CREATE INDEX IF NOT EXISTS idx_atoms_label ON atoms(label);
CREATE INDEX IF NOT EXISTS idx_atoms_content_hash ON atoms(tenant_id, space, content_hash);

-- Edge walks inside one space. Without these the planner served
-- ``source_id = ? AND tenant_id = ? AND space = ?`` from a (tenant_id, space)
-- index and scanned the whole space per lookup, which made the epoch's
-- propagation quadratic: 116 s at twenty thousand atoms. The outgoing index
-- runs on to the target and relation so that link_atoms' existence check is
-- a point lookup rather than a walk over a hub's edges. The single-column
-- source and target indexes stay: the foreign-key check on every parent
-- delete and the tenant-wide delete closure look edges up by endpoint alone.
CREATE INDEX IF NOT EXISTS idx_atoms_edge_out ON atoms(tenant_id, space, source_id, target_id, relation);
CREATE INDEX IF NOT EXISTS idx_atoms_edge_in ON atoms(tenant_id, space, target_id);

-- Nothing filters or orders by sti alone, and every boost and decay rewrote it.
DROP INDEX IF EXISTS idx_atoms_sti;

-- The forgotten atoms, which every open counts: the lexical index check
-- leaves them out, and the repair of the old forget() looks for them. The
-- stamp lives in metadata, stored after an atom's whole text, so counting
-- without this index read every atom's content: 45 ms per count at 250 MiB.
CREATE INDEX IF NOT EXISTS idx_atoms_forgotten ON atoms(tenant_id, space, type, confidence)
    WHERE {ATOM_FORGOTTEN};

{_VEC_SCHEMA_SQL};
{_WINDOWS_SCHEMA_SQL};

CREATE TABLE IF NOT EXISTS evidence (
    id                   TEXT PRIMARY KEY,
    atom_id              TEXT NOT NULL REFERENCES atoms(id),
    observed_probability REAL NOT NULL,
    weight               REAL DEFAULT 1.0,
    source_episode_id    TEXT,
    text                 TEXT,
    source               TEXT,
    tenant_id            TEXT NOT NULL,
    space                TEXT NOT NULL,
    created_at           TEXT DEFAULT (datetime('now')),
    processed            INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_evidence_pending ON evidence(processed, tenant_id, space);
CREATE INDEX IF NOT EXISTS idx_evidence_atom ON evidence(atom_id);

CREATE TABLE IF NOT EXISTS personality (
    tenant_id               TEXT NOT NULL,
    space                   TEXT NOT NULL,
    confidence_decay_rate   REAL DEFAULT 0.02,
    confidence_update_lr    REAL DEFAULT 0.3,
    min_confidence_to_surface REAL DEFAULT 0.1,
    sti_decay_rate          REAL DEFAULT 0.1,
    sti_boost_on_access     REAL DEFAULT 0.5,
    sti_propagation_factor  REAL DEFAULT 0.15,
    lti_promotion_threshold REAL DEFAULT 0.7,
    lti_decay_rate          REAL DEFAULT 0.01,
    agent_source_trust      REAL DEFAULT 0.5,
    valence_weight          REAL DEFAULT 0.2,
    valence_propagation     REAL DEFAULT 0.1,
    mood_inertia            REAL DEFAULT 0.8,
    w_similarity            REAL DEFAULT 0.35,
    w_sti                   REAL DEFAULT 0.25,
    w_confidence            REAL DEFAULT 0.20,
    w_lti                   REAL DEFAULT 0.10,
    w_valence               REAL DEFAULT 0.10,
    preset_name             TEXT DEFAULT 'balanced',
    epoch_count             INTEGER DEFAULT 0,
    created_at              TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (tenant_id, space)
);

CREATE TABLE IF NOT EXISTS aliases (
    alias       TEXT NOT NULL,
    atom_id     TEXT NOT NULL REFERENCES atoms(id),
    tenant_id   TEXT NOT NULL,
    space       TEXT NOT NULL,
    created_at  TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (alias, tenant_id, space)
);

CREATE INDEX IF NOT EXISTS idx_aliases_atom ON aliases(atom_id);

CREATE INDEX IF NOT EXISTS idx_atoms_label_norm ON atoms(tenant_id, u_lower(label));
CREATE INDEX IF NOT EXISTS idx_aliases_alias_norm ON aliases(tenant_id, u_lower(alias));

CREATE TABLE IF NOT EXISTS smrti_meta (key TEXT PRIMARY KEY, value TEXT);

-- The stated warnings, which recall looks for on every turn apart from its
-- candidate pool: a partial index keeps that a scan of the warnings alone,
-- not of the whole partition.
CREATE INDEX IF NOT EXISTS idx_atoms_warning ON atoms(tenant_id, space)
    WHERE {CRITICAL_WARNING_SQL};

CREATE TABLE IF NOT EXISTS epoch_lease (
    tenant_id       TEXT NOT NULL,
    space           TEXT NOT NULL,
    owner           TEXT,
    expires_at      REAL NOT NULL DEFAULT 0,
    completed_epoch INTEGER NOT NULL DEFAULT 0,
    completed_at    TEXT,
    PRIMARY KEY (tenant_id, space)
);

-- What forget() leaves behind, see ``core.tombstones``.
CREATE TABLE IF NOT EXISTS forgotten_texts (
    tenant_id   TEXT NOT NULL,
    space       TEXT NOT NULL,
    text_hash   TEXT NOT NULL,
    PRIMARY KEY (tenant_id, space, text_hash)
) WITHOUT ROWID;
"""

_READ_POOL_SIZE = 4


def _u_lower(value: Any) -> Any:
    """Unicode-aware lowercase for SQL — SQLite's LOWER() only folds ASCII.

    Registered deterministic, which is what lets the two ``*_norm`` indexes
    be built on it: entity resolution looks every mention up by
    ``u_lower(label)``, and without an index on that expression each lookup
    was a scan of the whole partition calling back into Python per row. The
    cost is that a connection without the function cannot write to ``atoms``
    or ``aliases`` — reads still work — so every writer goes through
    :func:`_make_connection`.
    """
    return value.lower() if isinstance(value, str) else value


def _make_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    # Under WAL, NORMAL cannot corrupt the file: a power cut can lose the
    # last commits, never the database. FULL syncs the log on every commit.
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA cache_size=-64000")
    conn.create_function("u_lower", 1, _u_lower, deterministic=True)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


class Database:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._write_conn: sqlite3.Connection | None = None
        self._write_lock = threading.Lock()
        self._read_pool: queue.Queue[sqlite3.Connection] = queue.Queue(maxsize=_READ_POOL_SIZE)
        self._migration_backup_done = False
        self._closed = False
        self._transaction_thread: int | None = None
        # Whether this build of SQLite carries FTS5. Retrieval reads it to
        # decide whether the lexical half of the search exists at all.
        self.fts_enabled = False

    @property
    def _in_memory(self) -> bool:
        """A private in-memory database exists only on the connection that
        opened it, so it gets no read pool: reads share the write connection."""
        return self._db_path == ":memory:"

    def initialize(self) -> None:
        self._write_conn = _make_connection(self._db_path)
        if not self._in_memory:
            for _ in range(_READ_POOL_SIZE):
                self._read_pool.put(_make_connection(self._db_path))
        with self._write_lock:
            self._migrate_vec_atoms()
            self._migrate_content_hash()
            self._migrate_personality_columns()
            self._migrate_intrinsic_valence()
            for statement in _SCHEMA_SQL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    self._write_conn.execute(stmt)
            self._write_conn.execute(_WINDOWS_TRIGGER_SQL)
            self._write_conn.commit()
            self._migrate_evidence_columns()
            self._init_atoms_fts()
            self._init_vector_format()
            self._repair_legacy_rows()
        self.optimize()

    def _init_vector_format(self) -> None:
        """Record which spaces hold vectors written in an older format.

        Runs once per file (``_VECTOR_FORMAT``). It writes one progress key
        per space that holds atoms whose embedding text has changed, and the
        epoch re-embeds them a batch at a time; no atom row is touched here,
        so opening an old file costs one scan of the table, not an encoding
        of it. A new file has no such atoms and is born current. The format
        is read again inside the transaction, since another process may have
        done this, and the epoch begun its work, while this one waited.
        """
        conn = self._write_conn
        format_sql = "SELECT value FROM smrti_meta WHERE key = 'vector_format'"
        row = conn.execute(format_sql).fetchone()
        if row is not None and row["value"] == _VECTOR_FORMAT:
            return
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(format_sql).fetchone()
            if row is None or row["value"] != _VECTOR_FORMAT:
                spaces = conn.execute(
                    f"SELECT DISTINCT tenant_id, space FROM atoms WHERE {REEMBED_CANDIDATE_SQL}"
                ).fetchall()
                conn.executemany(
                    "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES (?, '')",
                    [(reembed_key(r["tenant_id"], r["space"]),) for r in spaces],
                )
                conn.execute(
                    "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES ('vector_format', ?)",
                    (_VECTOR_FORMAT,),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def optimize(self) -> None:
        """Refresh the query planner's statistics where they have gone stale.

        Without statistics the planner assumes ``tenant_id = ? AND space = ?``
        picks out a handful of rows, and answers ``id IN (...)`` within a space
        by scanning the space rather than probing the primary key — 10 ms
        against 0.1 ms at twenty thousand atoms. ``PRAGMA optimize`` analyzes
        only the tables whose size has moved enough to matter, so it is cheap
        enough to run on every open and every few epochs. The 0x10000 bit
        makes it consider every table, not only those this connection has
        already queried, which on a connection just opened may be none. The
        analysis limit samples each index instead of reading all of it, so
        the cost stops growing with the graph and the plans come out the same.

        ANALYZE needs the write lock. When another process holds it past the
        busy timeout the statistics are left as they are, with a warning,
        rather than failing the open: they are an optimization, and the next
        call gathers them.

        A connection reads the statistics when it loads the schema, and an
        ANALYZE does not make the others reload theirs, so the pooled readers
        — which serve recall — are replaced afterwards. Draining the pool
        waits for readers in use to come back, so this must not be called by
        a thread holding one; the write lock is held throughout so that two
        callers cannot each drain half the pool and wait on the other.
        """
        with self._write_lock:
            try:
                self._write_conn.execute("PRAGMA analysis_limit=1000")
                self._write_conn.execute("PRAGMA optimize=0x10002")
            except sqlite3.OperationalError as exc:
                self._write_conn.rollback()
                logger.warning("planner statistics for %s not refreshed: %s", self._db_path, exc)
                return
            if self._in_memory:
                return
            stale = [self._read_pool.get() for _ in range(_READ_POOL_SIZE)]
            for conn in stale:
                conn.close()
                self._read_pool.put(_make_connection(self._db_path))

    _EVIDENCE_COLUMNS = ("text", "source")

    # The surfacing floor of the row's own space, for a repair that has to
    # know it without a Smrti instance in hand.
    _FLOOR_SQL = (
        "COALESCE((SELECT p.min_confidence_to_surface FROM personality p "
        "WHERE p.tenant_id = atoms.tenant_id AND p.space = atoms.space), 0.1)"
    )

    # The strongest negative claim an entity is the object of, which is the
    # tone the extractor would give it today. The claim may sit in any space
    # of the tenant, so the lookup is by target alone, on the index named for
    # the reason given in ``_cascade_delete``.
    _CLAIM_TONE_SQL = (
        "(SELECT MIN(r.valence) FROM atoms r INDEXED BY idx_atoms_target "
        "WHERE r.type = 'relation' "
        "AND r.target_id = atoms.id AND r.tenant_id = atoms.tenant_id "
        "AND r.valence < -0.3 AND r.relation NOT IN ({placeholders}))"
    )

    # Healing used to draw person -> associated -> concept placeholders at
    # confidence 0.2. Association discovery still draws ``associated`` edges
    # at 0.1, out of a person as readily as out of anything else, so no row
    # tells the two apart: the cleanup runs once per database, and this key
    # records that it has. Run on every open, it deleted discovery's live
    # edges each time. Discovery redraws its own on the next tenth epoch if
    # they are still warranted.
    _HUB_EDGE_MAX_CONFIDENCE = 0.2
    _HUB_CLEANUP_KEY = "repair_hub_edges"

    def _repair_legacy_rows(self) -> None:
        """Bring rows written by earlier releases in line with the current code.

        Two repairs run on every open. Each touches only rows in a shape the
        current code never writes, so it is idempotent: safe on every open,
        and it also mends whatever a process running older code writes in
        the meantime. The third runs once per database, because the shape it
        removes is one the current code writes too.

        * Extracted entities written before every creation path set the
          intrinsic valence pair (resolver-made, so no ``content``) have it
          NULL and are judged on the mood they absorb from their neighbours.
          Their original tone is knowable: the resolver creates them neutral,
          and the only thing that ever lowered it was a negative claim, whose
          valence the claim edge still carries. So it is rebuilt from the
          incoming claim edges — the lowest claim valence under -0.3, else 0
          — which is exactly what ``_lower_tone`` writes today. Episodes
          written before the split are left alone: nothing records the tone
          they were stored with.
        * Atoms forgotten by the old ``forget()``, which left them at the
          surfacing floor rather than under it, are sunk below it so the
          pruner can take them, as the current ``forget()`` does.
        * Once: the placeholder ``associated`` edges the old healing step
          drew out of every person atom are removed, with everything that
          references them. They made the person a hub joined to everything
          in the space.

        The file is snapshotted first whenever a row is going to change,
        unless a snapshot is already there (see ``_backup_before_migration``).
        """
        conn = self._write_conn
        if (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'atoms'"
            ).fetchone()
            is None
        ):
            return
        placeholders = ",".join("?" * len(STRUCTURAL_RELATIONS))
        claim_tone = self._CLAIM_TONE_SQL.format(placeholders=placeholders)

        legacy_entities = (
            "intrinsic_valence IS NULL AND content IS NULL AND type != 'relation'"
        )
        legacy_forgotten = f"{ATOM_FORGOTTEN} AND confidence >= {self._FLOOR_SQL}"

        entity_count = conn.execute(
            f"SELECT COUNT(*) FROM atoms WHERE {legacy_entities}"
        ).fetchone()[0]
        forgotten_count = conn.execute(
            f"SELECT COUNT(*) FROM atoms WHERE {legacy_forgotten}"
        ).fetchone()[0]
        hub_edges = self._pending_hub_edges(conn)
        if not (entity_count or forgotten_count or hub_edges is not None):
            return

        if entity_count or forgotten_count or hub_edges:
            self._backup_before_migration(replace=False)
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("PRAGMA defer_foreign_keys = ON")
            if entity_count:
                conn.execute(
                    f"""UPDATE atoms SET
                            intrinsic_valence = COALESCE({claim_tone}, 0.0),
                            intrinsic_intensity = ABS(COALESCE({claim_tone}, 0.0))
                        WHERE {legacy_entities}""",
                    (*STRUCTURAL_RELATIONS, *STRUCTURAL_RELATIONS),
                )
            if hub_edges is not None:
                self._delete_hub_edges(conn, hub_edges)
            if forgotten_count:
                conn.execute(
                    f"""UPDATE atoms SET confidence = MIN(confidence, 0.5 * {self._FLOOR_SQL})
                        WHERE {legacy_forgotten}"""
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _pending_hub_edges(self, conn: sqlite3.Connection) -> list[sqlite3.Row] | None:
        """The old healing step's hub edges, or None once their cleanup has run here."""
        if conn.execute(
            "SELECT 1 FROM smrti_meta WHERE key = ?", (self._HUB_CLEANUP_KEY,)
        ).fetchone():
            return None
        return conn.execute(
            "SELECT r.id, r.tenant_id FROM atoms r JOIN atoms p ON p.id = r.source_id "
            "WHERE r.type = 'relation' AND r.relation = 'associated' "
            "AND r.confidence <= ? AND p.entity_type = 'person'",
            (self._HUB_EDGE_MAX_CONFIDENCE,),
        ).fetchall()

    def _delete_hub_edges(self, conn: sqlite3.Connection, hub_edges: list[sqlite3.Row]) -> None:
        """Delete the hub edges with everything that references them, and record
        that the cleanup has run, inside the caller's transaction."""
        by_tenant: dict[str, list[str]] = {}
        for r in hub_edges:
            by_tenant.setdefault(r["tenant_id"], []).append(r["id"])
        for tenant_id, ids in by_tenant.items():
            self._cascade_delete(conn, ids, tenant_id)
        conn.execute(
            "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES (?, '1')",
            (self._HUB_CLEANUP_KEY,),
        )

    def _migrate_evidence_columns(self) -> None:
        """Add the columns that record what an observation was and who made it.

        Runs after the schema, since ``CREATE TABLE IF NOT EXISTS`` never
        revises an existing table. Rows written before the columns existed
        read as NULL: they recorded that something was observed, never what.
        """
        conn = self._write_conn
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(evidence)")}
        missing = [c for c in self._EVIDENCE_COLUMNS if c not in existing]
        if not missing:
            return
        self._backup_before_migration()
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            for column in missing:
                conn.execute(f"ALTER TABLE evidence ADD COLUMN {column} TEXT")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_atoms_fts(self) -> None:
        """Create the lexical index, backfilling a graph written before it existed.

        FTS5 is compiled into most SQLite builds but not all; where it is
        missing the engine keeps working on vector search alone rather than
        refusing to open the database.

        The backfill is keyed on the index holding fewer atoms than the graph
        does, not on the table being new. A process running a build without
        this code writes atoms and no lexical rows, and after such a writer has
        touched the database a one-time migration would already have run — so
        the check is re-made every open, and repairs whatever drifted.

        The index is also rebuilt when it was written in another format
        (``_FTS_FORMAT``, kept in ``smrti_meta``): a database indexed before
        unspaced scripts were segmented holds each Japanese or Chinese
        sentence as one token, which no query term can match.
        """
        conn = self._write_conn
        try:
            conn.execute(_FTS_SCHEMA_SQL)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS smrti_meta (key TEXT PRIMARY KEY, value TEXT)"
            )
            conn.commit()
        except sqlite3.OperationalError:
            self.fts_enabled = False
            return
        self.fts_enabled = True
        row = conn.execute("SELECT value FROM smrti_meta WHERE key = 'fts_format'").fetchone()
        current_format = row is not None and row["value"] == _FTS_FORMAT
        if (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'atoms'"
            ).fetchone()
            is None
        ):
            # A new database: everything it will hold is written by this build.
            if not current_format:
                conn.execute(
                    "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES ('fts_format', ?)",
                    (_FTS_FORMAT,),
                )
                conn.commit()
            return
        # Forgotten atoms are out of the index on purpose — ``forget()`` drops
        # their rows — so they are not counted as missing from it. Both counts
        # are read from indexes: the FTS5 docsize table holds one small row
        # per indexed atom, where counting the table itself read every text,
        # and the stored count is the type index less the forgotten index.
        indexed = conn.execute("SELECT COUNT(*) AS n FROM atoms_fts_docsize").fetchone()["n"]
        stored = conn.execute(
            f"""SELECT (SELECT COUNT(*) FROM atoms WHERE type != 'relation')
                     - (SELECT COUNT(*) FROM atoms WHERE {ATOM_FORGOTTEN} AND type != 'relation')
                       AS n"""
        ).fetchone()["n"]
        if indexed >= stored and current_format:
            return
        rows = conn.execute(
            f"SELECT id, label, content FROM atoms WHERE type != 'relation' AND NOT {ATOM_FORGOTTEN}"
        ).fetchall()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM atoms_fts")
            conn.executemany(
                "INSERT INTO atoms_fts (rowid, atom_id, label, content) VALUES (?, ?, ?, ?)",
                [
                    (stable_rowid(r["id"]), r["id"], lexical_text(r["label"]),
                     lexical_text(r["content"] or ""))
                    for r in rows
                ],
            )
            conn.execute(
                "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES ('fts_format', ?)",
                (_FTS_FORMAT,),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _migrate_content_hash(self) -> None:
        """Add the content_hash column to pre-existing DBs and backfill episodes."""
        conn = self._write_conn
        if (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'atoms'"
            ).fetchone()
            is None
        ):
            return
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(atoms)")}
        if "content_hash" in cols:
            return
        self._backup_before_migration()
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ALTER TABLE atoms ADD COLUMN content_hash TEXT")
            rows = conn.execute(
                "SELECT id, content FROM atoms WHERE type = 'episode' AND content IS NOT NULL"
            ).fetchall()
            conn.executemany(
                "UPDATE atoms SET content_hash = ? WHERE id = ?",
                [
                    (hashlib.sha256(r["content"].encode()).hexdigest(), r["id"])
                    for r in rows
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _migrate_intrinsic_valence(self) -> None:
        """Add the columns holding an atom's tone as written.

        Deliberately not backfilled. Propagation has already moved the stored
        valence away from what each old atom said, and nothing recovers the
        original: re-estimating it from the text would overwrite the handful
        that a caller stated on purpose, and copying the current value would
        just relabel the drift as intrinsic. NULL reads as "use what is there",
        so an existing graph behaves exactly as before and only new atoms carry
        the clean signal.
        """
        conn = self._write_conn
        if (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'atoms'"
            ).fetchone()
            is None
        ):
            return
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(atoms)")}
        missing = [c for c in ("intrinsic_valence", "intrinsic_intensity") if c not in cols]
        if not missing:
            return
        self._backup_before_migration()
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            for column in missing:
                conn.execute(f"ALTER TABLE atoms ADD COLUMN {column} REAL")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _backup_before_migration(self, replace: bool = True) -> None:
        """Snapshot the whole DB file before the first schema-altering migration.

        Each migration is transactional, but a file-level copy is the only
        rollback that also survives downgrading the package — restore the
        ``.pre-migration.bak`` file over the DB and the previous release runs
        as before. The SQLite backup API is used instead of a filesystem copy
        so the snapshot is consistent even with WAL frames not yet
        checkpointed into the main file. At most one snapshot per open; a
        later release's migration overwrites it, by which point this
        snapshot's state has already been validated by a successful upgrade.

        A data repair passes ``replace=False`` and only writes a snapshot
        where there is none. Repairs can find work on any open — beside a
        process running older code, on every one — and replacing the file
        each time overwrote the snapshot a downgrade needs with a copy of a
        file the new release had already changed.
        """
        if self._migration_backup_done or self._in_memory:
            return
        backup_path = self._db_path + ".pre-migration.bak"
        if not replace and os.path.exists(backup_path):
            return
        try:
            # A stale or corrupt leftover is not a valid backup destination.
            os.remove(backup_path)
        except FileNotFoundError:
            pass
        dest = sqlite3.connect(backup_path)
        try:
            self._write_conn.backup(dest)
        finally:
            dest.close()
        self._migration_backup_done = True

    _PERSONALITY_COLUMNS = (
        ("lti_decay_rate", 0.01),
        ("agent_source_trust", 0.5),
    )

    def _migrate_personality_columns(self) -> None:
        """Add personality columns introduced after a DB was first created.

        ``CREATE TABLE IF NOT EXISTS`` never revises an existing table, so
        columns are appended here and backfilled from the row's own preset —
        a maverick row must get maverick's value, not the column default.
        """
        conn = self._write_conn
        if (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'personality'"
            ).fetchone()
            is None
        ):
            return
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(personality)")}
        missing = [(c, d) for c, d in self._PERSONALITY_COLUMNS if c not in existing]
        if not missing:
            return

        from smrti.personality.params import PRESETS

        self._backup_before_migration()
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            for column, default in missing:
                conn.execute(
                    f"ALTER TABLE personality ADD COLUMN {column} REAL DEFAULT {default}"
                )
                conn.executemany(
                    f"UPDATE personality SET {column} = ? WHERE preset_name = ?",
                    [
                        (getattr(profile, column), name)
                        for name, profile in PRESETS.items()
                    ],
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _vec_rowids_are_stable(self) -> bool:
        """Whether stored vectors are already filed under their stable rowid.

        Sampling one row is enough: the rowids are assigned by one writer, so
        a table either uses them throughout or predates them. An empty table
        needs no rebuild.
        """
        conn = self._write_conn
        try:
            row = conn.execute(
                "SELECT rowid, atom_id FROM vec_atoms LIMIT 1"
            ).fetchone()
        except sqlite3.OperationalError:
            return True
        if row is None:
            return True
        return row["rowid"] == stable_rowid(row["atom_id"])

    def _migrate_vec_atoms(self) -> None:
        """Rebuild vec_atoms in place when created by a pre-space / L2 schema.

        Embeddings are copied out through a backup table, the table is
        recreated with the cosine metric and space partition key, and rows are
        restored joined to atoms for the space value — dropping relation-atom
        vectors and orphaned vectors in the same pass. Stored vectors are
        unchanged, only the distance metric interpretation moves to cosine.
        """
        conn = self._write_conn
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_atoms'"
        ).fetchone()
        have_backup = (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = '_vec_atoms_migrate'"
            ).fetchone()
            is not None
        )
        if row is None and not have_backup:
            return
        sql = (row["sql"] or "") if row else ""
        current = "space" in sql and "distance_metric=cosine" in sql
        if current and not have_backup and self._vec_rowids_are_stable():
            return
        self._backup_before_migration()
        # Explicit transaction: SQLite DDL is transactional, but Python's
        # legacy autocommit mode would otherwise commit each DDL statement
        # individually — a crash mid-migration must leave the old index (or a
        # restorable backup table) intact, never a silently empty one.
        try:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            if not have_backup:
                conn.execute(
                    "CREATE TABLE _vec_atoms_migrate AS SELECT atom_id, embedding, tenant_id FROM vec_atoms"
                )
            if row is not None:
                conn.execute("DROP TABLE vec_atoms")
            conn.execute(_VEC_SCHEMA_SQL)
            # The rowid has to be computed per row rather than in SQL, so the
            # copy comes back through Python in chunks — a graph large enough
            # for this to matter is exactly the one that must not be loaded
            # whole.
            cursor = conn.execute(
                """SELECT m.atom_id, m.embedding, m.tenant_id, a.space, a.label
                   FROM _vec_atoms_migrate m
                   JOIN atoms a ON a.id = m.atom_id
                   WHERE a.type != 'relation'"""
            )
            while True:
                chunk = cursor.fetchmany(2000)
                if not chunk:
                    break
                conn.executemany(
                    VEC_INSERT_SQL,
                    [
                        (
                            stable_rowid(r["atom_id"]), r["atom_id"], r["embedding"],
                            r["tenant_id"], r["space"], r["label"],
                        )
                        for r in chunk
                    ],
                )
            conn.execute("DROP TABLE _vec_atoms_migrate")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Row:
        with self._write_lock:
            try:
                cursor = self._write_conn.execute(sql, params)
                self._write_conn.commit()
                return cursor
            except Exception:
                self._write_conn.rollback()
                raise

    def execute_many(self, sql: str, params_list: list[tuple]) -> None:
        with self._write_lock:
            try:
                self._write_conn.executemany(sql, params_list)
                self._write_conn.commit()
            except Exception:
                self._write_conn.rollback()
                raise

    def execute_batch(self, statements: list[tuple]) -> None:
        """Execute multiple (sql, params) pairs in a single transaction."""
        with self._write_lock:
            try:
                for sql, params in statements:
                    self._write_conn.execute(sql, params)
                self._write_conn.commit()
            except Exception:
                self._write_conn.rollback()
                raise

    def delete_atoms(self, atom_ids: list[str], tenant_id: str) -> int:
        """Hard-delete *tenant_id*'s atoms among *atom_ids* with everything that
        references them, in one transaction. Returns the count of atoms removed.

        The closure is read inside the transaction that deletes it. Read
        through the pool before the write lock was taken, an edge committed
        in between — by another thread or another process — still pointed at
        an atom the delete then removed, and the commit failed its
        foreign-key check.
        """
        with self.transaction() as conn:
            return self.delete_atoms_in(conn, atom_ids, tenant_id)

    def delete_atoms_in(self, conn: sqlite3.Connection, atom_ids: list[str], tenant_id: str) -> int:
        """:meth:`delete_atoms` inside a :meth:`transaction` the caller holds, so
        the delete commits or rolls back with the rest of the caller's writes."""
        conn.execute("PRAGMA defer_foreign_keys = ON")
        return self._cascade_delete(conn, atom_ids, tenant_id)

    def _cascade_delete(self, conn: sqlite3.Connection, atom_ids: list[str], tenant_id: str) -> int:
        """Delete the closure of *atom_ids* within *tenant_id* on *conn*.

        Runs inside the caller's write transaction, with foreign-key checks
        deferred to its commit, so that the order of the deletes inside the
        closure does not matter. The ids are scoped to the tenant first: the
        caller's list is not trusted to hold only the tenant's atoms.

        The set grows to closure: the relation edges on the atoms, the edges
        on those edges (a ``contradicts`` edge between two claim edges), and
        so on, in any space of the tenant, since a bridge space points back
        into both parents. Evidence and aliases are filed against relation
        atoms too, and all three references are enforced foreign keys.

        The endpoint lookups name their index. Statistics gathered while a
        graph held few edges describe ``source_id`` and ``target_id`` as
        almost all NULL, and the planner then preferred to scan the whole
        tenant for each one.
        """
        doomed: dict[str, None] = {}
        for chunk in _chunks(list(dict.fromkeys(atom_ids))):
            ph = ",".join("?" * len(chunk))
            doomed.update(
                (r["id"], None)
                for r in conn.execute(f"SELECT id, tenant_id FROM atoms WHERE id IN ({ph})", chunk)
                if r["tenant_id"] == tenant_id
            )
        frontier = list(doomed)
        while frontier:
            found: dict[str, None] = {}
            for chunk in _chunks(frontier):
                ph = ",".join("?" * len(chunk))
                for column, index in (("source_id", "idx_atoms_source"), ("target_id", "idx_atoms_target")):
                    found.update(
                        (r["id"], None)
                        for r in conn.execute(
                            f"""SELECT id FROM atoms INDEXED BY {index}
                                WHERE {column} IN ({ph}) AND type = 'relation' AND tenant_id = ?""",
                            (*chunk, tenant_id),
                        )
                        if r["id"] not in doomed
                    )
            doomed.update(found)
            frontier = list(found)

        ids = list(doomed)
        for chunk in _chunks(ids):
            ph = ",".join("?" * len(chunk))
            for sql, params in (
                *vec_delete(chunk),
                *fts_delete(self, chunk),
                (f"DELETE FROM evidence WHERE atom_id IN ({ph})", tuple(chunk)),
                (f"DELETE FROM aliases WHERE atom_id IN ({ph})", tuple(chunk)),
                (f"DELETE FROM atoms WHERE id IN ({ph})", tuple(chunk)),
            ):
                conn.execute(sql, params)
        return len(ids)

    def meta_get(self, key: str) -> str | None:
        """A value from ``smrti_meta``, the database's own key-value record of
        which formats and one-time changes it has been through."""
        row = self.fetchone("SELECT value FROM smrti_meta WHERE key = ?", (key,))
        return row["value"] if row else None

    def meta_set(self, key: str, value: str) -> None:
        self.execute(
            "INSERT OR REPLACE INTO smrti_meta (key, value) VALUES (?, ?)", (key, value)
        )

    @contextmanager
    def transaction(self):
        """One ``BEGIN IMMEDIATE`` transaction on the write connection.

        Reads inside it see the rows its writes change, and no other
        connection, in this process or another, can write until it commits.
        ``execute`` commits per call and ``fetchall`` reads on a pooled
        connection, so a read there and a write there are two transactions
        with a gap between them — two processes reading the same pending
        evidence in that gap each applied it. Inside, use only the connection
        yielded: ``execute`` would wait on the lock held here.
        """
        with self._write_lock:
            conn = self._write_conn
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            self._transaction_thread = threading.get_ident()
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                self._transaction_thread = None

    @contextmanager
    def _read_conn(self):
        # A closed database has an empty pool, and waiting on it would block
        # the caller forever: a handle kept past close() — a server's cached
        # instance outliving its database — must fail, not hang.
        if self._closed:
            raise sqlite3.ProgrammingError(f"the database {self._db_path} is closed")
        if self._in_memory:
            # Reads share the write connection here, under its lock — except
            # inside this thread's own transaction, which already holds it.
            if self._transaction_thread == threading.get_ident():
                yield self._write_conn
                return
            with self._write_lock:
                yield self._write_conn
            return
        conn = self._read_pool.get()
        try:
            yield conn
        finally:
            self._read_pool.put(conn)

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._read_conn() as conn:
            cursor = conn.execute(sql, params)
            return cursor.fetchall()

    def fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._read_conn() as conn:
            cursor = conn.execute(sql, params)
            return cursor.fetchone()

    def close(self) -> None:
        self._closed = True
        if self._write_conn:
            self._write_conn.close()
            self._write_conn = None
        while not self._read_pool.empty():
            try:
                conn = self._read_pool.get_nowait()
                conn.close()
            except queue.Empty:
                break

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
