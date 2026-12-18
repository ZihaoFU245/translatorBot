"""Unit tests for chunking, GPU micro-batching, language routing, and checkpointing."""

from __future__ import annotations

import asyncio
import stat
import threading
import time
from pathlib import Path

import pytest

from translator_bot.bot_client import CheckpointStore, IssuerAuthError, TokenManager
from translator_bot.config import BotConfig
from translator_bot.engine import TranslationEngine, chunk_text, select_compute_type


class _FakeBackend:
    """Deterministic fake backend verifying micro-batching and chunk sizes."""

    def __init__(self, delay_s: float = 0.01) -> None:
        self.delay_s = delay_s
        self.batches: list[list[tuple[str, str, str]]] = []
        self._lock = threading.Lock()

    @property
    def device_label(self) -> str:
        return "fake-cuda (int8_float16)"

    @property
    def model_label(self) -> str:
        return "fake-nllb-600M"

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def translate_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        with self._lock:
            self.batches.append(list(items))
        time.sleep(self.delay_s)
        return [f"[{src}->{tgt}] {txt}" for txt, src, tgt in items]

    def close(self) -> None:
        pass


def test_chunk_text_preserves_paragraphs_and_bounds_tokens():
    para1 = " ".join(f"w{i}." for i in range(60))
    para2 = " ".join(f"x{i}." for i in range(60))
    text = f"{para1}\n\n{para2}"

    count_tokens = lambda s: len(s.split())
    doc = chunk_text(text, max_chunk_tokens=25, count_tokens=count_tokens)
    assert len(doc.chunks) >= 6
    assert all(count_tokens(c) <= 25 for c in doc.chunks)

    rejoined = doc.reassemble(list(doc.chunks))
    assert "\n\n" in rejoined
    assert rejoined.split("\n\n")[0].replace(" ", "") == para1.replace(" ", "")
    assert rejoined.split("\n\n")[1].replace(" ", "") == para2.replace(" ", "")


@pytest.mark.asyncio
async def test_micro_batcher_coalesces_parallel_requests():
    backend = _FakeBackend(delay_s=0.005)
    engine = TranslationEngine(
        backend,
        default_primary="en",
        default_secondary="zh",
        batch_window_ms=25,
        max_batch_items=32,
    )
    engine.start()
    try:
        tasks = [
            engine.translate(f"Hello number {i}, how are you doing today?", target_lang="ja")
            for i in range(12)
        ]
        results = await asyncio.gather(*tasks)
        assert len(results) == 12
        for i, res in enumerate(results):
            assert res.source_lang == "en"
            assert res.target_lang == "ja"
            assert f"Hello number {i}" in res.text
        # All 12 concurrent requests should coalesce into 1–2 GPU batches, not 12!
        assert len(backend.batches) <= 2
        assert engine.stats.max_batch_seen >= 6
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_default_pair_bidirectional_routing():
    backend = _FakeBackend(delay_s=0.0)
    engine = TranslationEngine(backend, default_primary="en", default_secondary="zh", batch_window_ms=5)
    engine.start()
    try:
        r_en = await engine.translate("Good morning everyone, let's begin the meeting.")
        assert r_en.source_lang == "en"
        assert r_en.target_lang == "zh"

        r_zh = await engine.translate("大家早上好，我们现在开始今天的会议。")
        assert r_zh.source_lang == "zh"
        assert r_zh.target_lang == "en"

        r_same = await engine.translate("Hello world, this is English.", target_lang="en")
        assert r_same.skipped_same_language is True
        assert r_same.chunks == 0
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_checkpoint_store_atomic_0600_roundtrip(tmp_path: Path):
    state_file = tmp_path / "nested" / "state.json"
    store = CheckpointStore(state_file)
    store.account_id = "acct-123"
    store.cursors["room-1"] = 42
    store.revisions["room-1"] = 9
    await store.save()

    mode = stat.S_IMODE(state_file.stat().st_mode)
    assert mode == 0o600

    loaded = CheckpointStore(state_file)
    loaded.load()
    assert loaded.account_id == "acct-123"
    assert loaded.cursors == {"room-1": 42}
    assert loaded.revisions == {"room-1": 9}


@pytest.mark.asyncio
async def test_token_manager_replace_fallback_and_issuer_401(tmp_path: Path):
    import httpx

    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = None
        if request.content:
            import json
            body = json.loads(request.content.decode())
        calls.append((request.method, request.url.path, body))
        if request.url.path.endswith("/capabilities"):
            return httpx.Response(
                200,
                json={"operations": ["read", "send", "activity"], "credentials": {"used": 2, "limit": 8}},
            )
        if request.url.path.endswith("/credentials") and request.method == "POST":
            assert body is not None
            if body.get("replace") == "stale-id":
                return httpx.Response(
                    404,
                    json={"error": {"code": "not_found", "message": "credential gone", "retryable": False}},
                )
            return httpx.Response(
                200,
                json={"id": "fresh-id", "token": "bot_" + "a" * 64, "expires": int(time.time()) + 86000},
            )
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "nope", "retryable": False}})

    cfg = BotConfig(
        chat_url=f"{'http'}://127.0.0.1:3000/",
        bot_issuer_token="bot_" + "f" * 64,
        bot_token=None,
        bot_conversations=None,
        clear_stale_workers=False,
        worker_label="translator-worker",
        worker_ttl_seconds=86000,
        worker_rotate_before_seconds=14400,
        state_path=tmp_path / "state.json",
        model_dir=tmp_path / "model",
        tokenizer_id="dummy",
        device="cpu",
        compute_type="int8",
        beam_size=2,
        batch_window_ms=15,
        max_batch_items=32,
        max_batch_tokens=2048,
        max_chunk_tokens=360,
        max_in_flight=32,
        max_concurrent_sends=6,
        max_writes_per_10s=24,
        default_primary="en",
        default_secondary="zh",
        ignore_bot_messages=True,
        show_language_tag=True,
        log_level="INFO",
    )

    # 1. Replace target gone (404) must fall back to fresh mint on the same call.
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tm = TokenManager(cfg, client)
        from translator_bot.bot_client import WorkerCredential

        tm._credential = WorkerCredential(
            token="bot_" + "0" * 64,
            credential_id="stale-id",
            expires=int(time.time()) - 10,
            operations=frozenset({"read", "send"}),
        )
        cred = await tm.rotate(force_fresh=False)
        assert cred.credential_id == "fresh-id"
        post_calls = [b for m, p, b in calls if m == "POST" and p.endswith("/credentials")]
        assert len(post_calls) == 2
        assert post_calls[0]["replace"] == "stale-id"
        assert "replace" not in post_calls[1]

    # 2. Rejected issuer token (401) must raise IssuerAuthError immediately.
    def reject_issuer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"code": "unauthorized", "message": "issuer revoked", "retryable": False}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject_issuer)) as client:
        tm = TokenManager(cfg, client)
        with pytest.raises(IssuerAuthError):
            await tm.ensure_token()


def test_select_compute_type_cross_platform_negotiation():
    # Tensor-core CUDA GPU (Turing/Ampere/Ada/Blackwell)
    assert select_compute_type("cuda", "auto", {"int8_float16", "float16", "int8", "float32"}) == "int8_float16"
    # Older CUDA GPU (e.g. Pascal) without int8_float16/float16
    assert select_compute_type("cuda", "int8_float16", {"int8", "float32"}) == "int8"
    assert select_compute_type("cuda", "auto", {"float32"}) == "float32"
    # CPU / macOS Apple Silicon (downgrades unsupported int8_float16 cleanly)
    assert select_compute_type("cpu", "auto", {"int8", "float32"}, is_apple_silicon=True) == "int8"
    assert select_compute_type("cpu", "int8_float16", {"int8", "int8_float32", "float32"}) == "int8"
    # Explicit supported choice is respected
    assert select_compute_type("cuda", "float16", {"int8_float16", "float16", "float32"}) == "float16"
