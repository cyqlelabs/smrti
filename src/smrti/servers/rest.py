"""FastAPI REST server for smrti."""
from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from smrti import Smrti
from smrti.servers import config as cfg
from smrti.servers.common import (
    BodyLimit,
    api_key_middleware,
    api_root,
    cached_instance,
    drain,
    evicted_instances,
    serve,
    tenant_for,
    upstream_authorization,
)
from smrti.servers.mcp import create_smrti, handle_tool
from smrti.servers.reflect_loop import run_reflect_loop
from smrti.servers.viz_routes import create_viz_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(run_reflect_loop(_all_mems))
    yield
    task.cancel()
    # The extractions still running are graphs for memories the client was
    # already told it stored; they used to be dropped at shutdown.
    await drain(_background_tasks)


app = FastAPI(
    title="Smrti Memory API",
    description="AtomSpace-inspired memory engine for AI agents",
    version="0.1.0",
    lifespan=lifespan,
)
# Inside the auth middleware, which a request passes first: its receive
# wrapper runs the route in a task group, and a 413 raised from beneath it
# reached FastAPI's body parser as some other error and became a 400.
app.add_middleware(BodyLimit)
app.middleware("http")(api_key_middleware)

_mem: Optional[Smrti] = None

# Per-space Smrti instances minted for requests naming a space other than the
# configured one — bounded LRU, oldest evicted on overflow (wrapper only; the
# registry owns the underlying Database connections).
_space_mems: OrderedDict[str, Smrti] = OrderedDict()
_SPACE_MEMS_MAX = 64

# Instances for tenants other than the configured one — reached only by a key
# bound to them (SMRTI_API_KEYS) — keyed by (tenant, space) and bounded the
# same way. A space of "" is that tenant's view of the configured space.
_tenant_mems: OrderedDict[tuple[str, str], Smrti] = OrderedDict()

# Guards both caches' dictionaries (see cached_instance). Instances are also
# resolved in the executor: minting one writes its personality row, which
# waits on any epoch holding the write lock, and on the event loop that wait
# stalled every other request.
_mints = threading.Lock()

# Strong references to fire-and-forget tasks so the GC cannot cancel them mid-flight
_background_tasks: set[asyncio.Task] = set()


def get_mem(space: Optional[str] = None, tenant: Optional[str] = None) -> Smrti:
    """Return the Smrti instance for *space* — the env-configured one when unset.

    An unset or empty space keeps the exact pre-space behavior (including the
    SMRTI_READ_SPACES overlay); any other name gets its own instance writing to
    that space and reading only it unless the request says otherwise. An unset
    *tenant* is the configured one; another tenant gets the same treatment in
    its own partition.

    Routes call it from the executor (see ``_amem_for``); ``_mints`` guards
    the caches (see :func:`cached_instance`).
    """
    home = _home()
    if tenant and tenant != home.tenant_id:
        return _tenant_mem(tenant, space or "")
    if not space or space == home.write_space:
        return home
    return cached_instance(
        _space_mems, space,
        lambda: Smrti(
            db_path=cfg.DB,
            personality=cfg.PERSONALITY,
            tenant_id=cfg.TENANT_ID,
            write_space=space,
            ignore_patterns=cfg.IGNORE_PATTERNS or None,
            temporal=cfg.TEMPORAL,
        ),
        _mints, _SPACE_MEMS_MAX, _background_tasks,
    )


def _home() -> Smrti:
    """The configured instance, built once."""
    global _mem
    if _mem is None:
        fresh = create_smrti()
        with _mints:
            if _mem is None:
                _mem = fresh
    return _mem


def _tenant_mem(tenant: str, space: str) -> Smrti:
    if space == cfg.SPACE:
        space = ""  # the configured space by name is the same partition and overlay
    return cached_instance(
        _tenant_mems, (tenant, space),
        lambda: Smrti(
            db_path=cfg.DB,
            personality=cfg.PERSONALITY,
            tenant_id=tenant,
            write_space=space or cfg.SPACE,
            read_spaces=None if space else cfg.READ_SPACES,
            ignore_patterns=cfg.IGNORE_PATTERNS or None,
            temporal=cfg.TEMPORAL,
        ),
        _mints, _SPACE_MEMS_MAX, _background_tasks,
    )


def _mem_for(request: Request, space: Optional[str] = None) -> Smrti:
    """The instance a request acts on: its space, in the tenant its key allows.

    REST serves the configured tenant, as it always has. A key bound to
    tenants (SMRTI_API_KEYS) acts on its first instead, or on another of its
    own named with X-Smrti-Tenant-Id, which the auth middleware has checked.
    """
    tenant = tenant_for(request, None, cfg.TENANT_ID)
    return get_mem(space) if tenant == cfg.TENANT_ID else get_mem(space, tenant)


async def _amem_for(request: Request, space: Optional[str] = None) -> Smrti:
    """:func:`_mem_for`, resolved off the event loop."""
    return await _run_sync(_mem_for, request, space)


def _all_mems() -> list[Smrti]:
    """Every instance for the reflect loop — each space gets its own epochs.

    The loop calls this on the event loop, so a configured instance no
    request has built yet is left out rather than minted here: it has no
    activity to consolidate. Evicted instances still holding activity are
    included (see :func:`evicted_instances`).
    """
    home = [] if _mem is None else [_mem]
    with _mints:
        cached = [*_space_mems.values(), *_tenant_mems.values()]
    return [*home, *cached, *evicted_instances()]


async def _run_sync(fn, *args):
    """Run blocking work (ONNX inference, SQLite) off the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, fn, *args)


def _other_space_mem(request: Request, space: Optional[str], other_space: str) -> Smrti:
    """Resolve the instance for a two-space operation, refusing a self-compare.

    Both operations are defined between *different* spaces. Against itself
    overlap is the trivial 1.0 — bought with a 500-atom scan and an embedding
    pass per atom — and a merge is worse than useless: it would materialize a
    ``x_x_x`` bridge of every atom paired with itself, permanently, in a space
    nothing else writes. Refusing costs the caller one 400 and no graph.
    """
    mem = _mem_for(request, space)
    if other_space == mem.write_space:
        raise HTTPException(
            status_code=400,
            detail=f"other_space must differ from the write space ({mem.write_space})",
        )
    return mem


app.include_router(create_viz_router(lambda t, s: get_mem()))


# A space name is a partition key on every atom, a cache key for the per-space
# instance, and a personality row of its own — long enough to be expressive,
# capped so a malformed value cannot become any of those.
SPACE_MAX_LEN = 128
SpaceName = Annotated[str, Field(max_length=SPACE_MAX_LEN)]


class RememberRequest(BaseModel):
    content: str
    type: str = "episode"
    probability: float = 0.8
    valence: Optional[float] = None
    intensity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: str = "user"
    # Answer with the episode already stored under this exact text instead of
    # storing another. For a client that sends every turn it sees.
    unless_stored: bool = False
    space: Optional[SpaceName] = None

    @field_validator("source")
    @classmethod
    def _known_source(cls, v: str) -> str:
        if v not in ("user", "agent"):
            raise ValueError("source must be 'user' or 'agent'")
        return v

    @model_validator(mode="after")
    def _once_is_for_episodes(self) -> "RememberRequest":
        if self.unless_stored and self.type != "episode":
            raise ValueError("unless_stored applies to episodes only")
        return self


class RecallRequest(BaseModel):
    query: str
    top_k: int = 10
    # None: the personality's min_confidence_to_surface decides.
    min_confidence: Optional[float] = None
    space: Optional[SpaceName] = None
    read_spaces: Optional[list[SpaceName]] = Field(default=None, max_length=32)
    # Both off is a read that leaves no trace: no attention boost on what
    # came back and no evidence judgement over it — a warm-up, or a caller
    # that reranks and attends for itself.
    boost: bool = True
    rerank: bool = True

    @field_validator("query")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query must not be empty or whitespace-only")
        return v


class BelieveRequest(BaseModel):
    statement: str
    probability: float
    evidence: Optional[str] = None
    valence: Optional[float] = None
    intensity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: str = "user"
    space: Optional[SpaceName] = None

    @field_validator("source")
    @classmethod
    def _known_source(cls, v: str) -> str:
        if v not in ("user", "agent"):
            raise ValueError("source must be 'user' or 'agent'")
        return v


class ReflectRequest(BaseModel):
    space: Optional[SpaceName] = None


# An atom id is a UUID; the cap is on the shape, not on the space of names.
AtomId = Annotated[str, Field(max_length=64)]


class ForgetRequest(BaseModel):
    # Either a query, whose clear matches are forgotten, or the exact ids of
    # memories a caller recalled and inspected. Ids win when both are given.
    query: Optional[str] = None
    atom_ids: Optional[list[AtomId]] = Field(default=None, min_length=1, max_length=64)
    # Also forget what extraction derived only from the forgotten memories.
    cascade: bool = False
    reason: Optional[str] = None
    space: Optional[SpaceName] = None

    @model_validator(mode="after")
    def _names_something(self) -> "ForgetRequest":
        if not self.atom_ids and (not self.query or not self.query.strip()):
            raise ValueError("query must not be empty or whitespace-only when no atom_ids are given")
        return self


class ReinforceRequest(BaseModel):
    # A batch is what a client reports after one turn, so a few dozen ids is
    # generous; an unbounded list is a whole-graph write behind one request.
    atom_ids: list[AtomId] = Field(min_length=1, max_length=64)
    weight: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    space: Optional[SpaceName] = None


class PersonalityRequest(BaseModel):
    action: str  # "get", "set", "preset"
    preset: Optional[str] = None
    params: Optional[dict] = None
    space: Optional[SpaceName] = None


class SpaceQueryRequest(BaseModel):
    op: str  # "overlap", "intersection", "diff"
    other_space: SpaceName
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    space: Optional[SpaceName] = None

    @field_validator("op")
    @classmethod
    def _known_op(cls, v: str) -> str:
        if v not in ("overlap", "intersection", "diff"):
            raise ValueError("op must be 'overlap', 'intersection', or 'diff'")
        return v


class SpaceMergeRequest(BaseModel):
    other_space: SpaceName
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    min_jaccard: float = Field(default=0.1, ge=0.0, le=1.0)
    space: Optional[SpaceName] = None


@app.post("/remember")
async def remember(req: RememberRequest, request: Request):
    mem = await _amem_for(request, req.space)
    result = await _run_sync(handle_tool, mem, "smrti_remember", req.model_dump())
    if cfg.EXTRACT:
        episode_id = result.get("atom_id", "")
        if episode_id and result["status"] == "ok":
            from smrti.extraction.extract import extract_and_link_serialized
            auth = upstream_authorization(request)
            task = asyncio.create_task(
                extract_and_link_serialized(
                    episode_id, req.content, mem, auth, cfg.EXTRACT_MODEL, api_root(cfg.EXTRACT_URL),
                    req.source, mode=cfg.EXTRACT_MODE,
                )
            )
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
    return result


@app.post("/recall")
async def recall(req: RecallRequest, request: Request):
    return await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_recall", req.model_dump())


@app.post("/reflect")
async def reflect(request: Request, req: Optional[ReflectRequest] = None):
    return await _run_sync(handle_tool, await _amem_for(request, req.space if req else None), "smrti_reflect", {})


@app.post("/reinforce")
async def reinforce(req: ReinforceRequest, request: Request):
    """Report that these memories were used, so being used can build confidence."""
    return await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_reinforce", req.model_dump()
    )


class AttendRequest(BaseModel):
    atom_ids: list[AtomId] = Field(min_length=1, max_length=64)
    space: Optional[SpaceName] = None


@app.post("/attend")
async def attend(req: AttendRequest, request: Request):
    """Give these memories the access boost recall would have given them.

    For a caller that recalled with a wide ``top_k`` and no boost, reranked
    the candidates itself and injected a few: the few it read are boosted,
    the rest are not. Attention, not evidence — ``/reinforce`` is the other.
    """
    return await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_attend", req.model_dump())


@app.post("/believe")
async def believe(req: BelieveRequest, request: Request):
    return await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_believe", req.model_dump())


@app.post("/forget")
async def forget(req: ForgetRequest, request: Request):
    return await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_forget", req.model_dump())


@app.get("/personality")
async def get_personality(request: Request, space: Optional[SpaceName] = Query(None)):
    """The personality row of a space, or {} for a space nobody has written.

    Read straight from the database rather than through the space's
    instance: minting one writes its personality row, so asking about three
    unused spaces used to create three rows.
    """
    home = await _run_sync(get_mem)
    tenant = tenant_for(request, None, cfg.TENANT_ID)
    row = await _run_sync(
        home.db.fetchone,
        "SELECT * FROM personality WHERE tenant_id = ? AND space = ?",
        (tenant, space or home.write_space),
    )
    return dict(row) if row else {}


@app.put("/personality")
async def set_personality(req: PersonalityRequest, request: Request):
    result = await _run_sync(handle_tool, await _amem_for(request, req.space), "smrti_personality", req.model_dump()
    )
    # A profile the engine refuses is the caller's mistake; answering 200 with
    # the refusal inside the body let a client believe the change took.
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.post("/space_query")
async def space_query(req: SpaceQueryRequest, request: Request):
    """Compare two spaces: op=overlap (Jaccard), op=intersection, op=diff."""
    mem = await _run_sync(_other_space_mem, request, req.space, req.other_space)
    return await _run_sync(handle_tool, mem, "smrti_space_query", req.model_dump())


@app.post("/space_merge")
async def space_merge(req: SpaceMergeRequest, request: Request):
    """Materialize a bridge space from the overlap between two spaces."""
    mem = await _run_sync(_other_space_mem, request, req.space, req.other_space)
    return await _run_sync(handle_tool, mem, "smrti_space_merge", req.model_dump())


@app.delete("/spaces/current")
async def clear_current_space(request: Request, space: Optional[SpaceName] = Query(None)):
    count = await _run_sync((await _amem_for(request, space)).clear_space)
    return {"status": "ok", "deleted": count}


def run_rest_server(host: str = "0.0.0.0", port: int = 8420) -> None:
    serve(app, host, port)
