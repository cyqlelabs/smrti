"""Credentials never reach the database, the indexes or the extraction model."""
from __future__ import annotations

import asyncio
import random
import string
import time
from unittest.mock import AsyncMock, patch

import pytest

from smrti import Smrti
from smrti.core.redact import mask_secrets
from smrti.extraction import extract
from smrti.servers import proxy

_ALNUM = string.ascii_letters + string.digits


def _body(length: int, alphabet: str = _ALNUM) -> str:
    """The random part of a credential. Built here, so that no scanner reads
    this file as holding one."""
    return "a1B" + "".join(random.Random(length).choices(alphabet, k=length - 3))


@pytest.fixture
def mem(tmp_path):
    return Smrti(db_path=str(tmp_path / "memory.db"), tenant_id="t", write_space="s")


@pytest.mark.parametrize("kept, secret", [
    ("AKIA", _body(16, string.ascii_uppercase + string.digits).upper()),
    ("ghp_", _body(36)),
    ("github_pat_", _body(60, _ALNUM + "_")),
    ("glpat-", _body(20)),
    ("sk-ant-api03-", _body(95, _ALNUM + "-_")),
    ("sk-proj-", _body(48)),
    ("sk-or-v1-", _body(64, "0123456789abcdef").lower()),
    ("sk-", _body(48)),
    ("sk_live_", _body(24)),
    ("xoxb-", "123456789012-" + _body(24)),
    ("AIza", _body(35)),
    ("npm_", _body(36)),
    ("hf_", _body(34)),
    ("postgres://bob:", _body(12) + "@db.internal/app"),
])
def test_a_credential_is_cut_to_its_prefix_in_any_script(kept, secret):
    hidden = secret.split("@")[0]
    for text in (f"the key is {kept}{secret}, rotate it", f"密钥是{kept}{secret}。"):
        masked = mask_secrets(text)

        assert hidden not in masked
        assert f"{kept}***" in masked
        assert masked[-1] == text[-1]
        assert mask_secrets(masked) == masked


def test_a_private_key_block_is_masked_whole_or_cut_short():
    lines = "\n".join(_body(64, _ALNUM + "+/") for _ in range(4))
    header = "-----BEGIN RSA PRIVATE KEY-----"

    assert mask_secrets(f"{header}\n{lines}\n-----END RSA PRIVATE KEY-----\nthanks") == f"{header}***\nthanks"
    assert mask_secrets(f"{header}\\n{_body(64)}\\n-----END RSA PRIVATE KEY-----") == f"{header}***"
    assert mask_secrets(f"{header}\n{lines}\nthat is all I have") == f"{header}***\nthat is all I have"


@pytest.mark.parametrize("text", [
    "commit 7eeaa22b6c1d4f0e9a8b7c6d5e4f3a2b1c0d9e8f fixed it",
    "request 3663a04c-394e-41e0-959e-3b0cd2b29e52 failed",
    "sk-learn-preprocessing-pipeline-v2 and task-1234567890123456789012",
    "the box is at http://localhost:8080/user@example and https://a.b/c:d@e",
    "mail bob@example.com, meet at 10:30, path a/b:c@d",
    "a PEM file opens with -----BEGIN PRIVATE KEY----- and then base64",
    "keep the `-----BEGIN PRIVATE KEY-----` and `-----END PRIVATE KEY-----` lines",
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk",
])
def test_what_only_looks_like_a_credential_is_stored_as_written(text):
    assert mask_secrets(text) == text


@pytest.mark.parametrize("prefix", ["sk-", "sk-a-", "eyJ-", "-----BEGIN PRIVATE KEY-----"])
def test_a_message_of_nothing_but_prefixes_is_scanned_once(prefix):
    """Each prefix started a scan of everything after it: a hundred kilobytes
    of "sk-" held the thread for 38 seconds. It takes a hundredth of one."""
    text = prefix * (100_000 // len(prefix))
    started = time.perf_counter()

    assert mask_secrets(text) == text
    assert time.perf_counter() - started < 1.0


def test_no_column_index_or_model_call_ever_holds_a_pasted_key(mem, tmp_path):
    """An AWS key and a GitHub token were stored and recalled word for word.
    The servers also hand extraction the text as it arrived, so the key went
    to its endpoint and could come back as an entity."""
    token = "ghp_" + _body(36)
    turn = f"my token is {token}"
    claims = AsyncMock(return_value=None)

    with (
        patch.object(proxy, "get_mem", return_value=mem),
        patch.object(extract, "extract_claims_only", claims),
        patch("smrti.extraction.ner.get_ner") as get_ner,
    ):
        get_ner.return_value.extract.side_effect = lambda text, *a, **k: [
            {"name": text.split()[-1], "type": "concept"}, {"name": "token", "type": "concept"},
        ]
        episode = proxy._remember_now(turn, "t", "s", "user", None)
        assert proxy._remember_now(turn, "t", "s", "user", None) == ""
        asyncio.run(extract.extract_and_link_serialized(
            episode, turn, mem, "", "m", "http://upstream.invalid"))
    mem.believe(f"use {token}", 0.9, evidence=f"the user sent {token}")

    assert claims.await_count == 1
    assert "***" in claims.await_args.args[0]
    mem.db.close()
    raw = b"".join(path.read_bytes() for path in tmp_path.glob("memory.db*"))
    assert token.encode() not in raw
    assert b"ghp_***" in raw
