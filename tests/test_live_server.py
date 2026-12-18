"""End-to-end live integration test against a real CommonRoom chatd server."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import websockets

from translator_bot.bot_client import TranslatorBotClient
from translator_bot.config import BotConfig
from translator_bot.engine import TranslationEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHATD = REPO_ROOT / "target" / "debug" / "chatd"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "nllb-200-distilled-600M-ct2"

_BOT_TOKEN_RE = re.compile(r"\bbot_[a-f0-9]{64}\b")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _contains_cjk(text: str) -> bool:
    return any(0x4E00 <= ord(ch) <= 0x9FFF for ch in text)


def _contains_kana(text: str) -> bool:
    return any(0x3040 <= ord(ch) <= 0x30FF for ch in text)


class LiveChatd:
    """Manages an isolated CommonRoom chatd subprocess with stdin provisioning."""

    def __init__(self, binary: Path, data_dir: Path, port: int) -> None:
        self.binary = binary
        self.data_dir = data_dir
        self.port = port
        http_scheme, ws_scheme = "http", "ws"
        self.url = f"{http_scheme}://127.0.0.1:{port}/"
        self.ws_url = f"{ws_scheme}://127.0.0.1:{port}/ws?delta=1"
        self.proc: subprocess.Popen[str] | None = None
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CHAT_DATA"] = str(self.data_dir)
        env["CHAT_BIND"] = f"127.0.0.1:{self.port}"
        env["RUST_LOG"] = "chat=info"
        self.proc = subprocess.Popen(
            [str(self.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

        # Wait for /api/health
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{self.url}api/health", timeout=1.0)
                if r.status_code == 200 and r.text.strip() == "ok":
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"chatd exited early ({self.proc.returncode}):\n" + "\n".join(self._lines))
            time.sleep(0.1)
        raise RuntimeError("Timed out waiting for chatd /api/health")

    def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            with self._cond:
                self._lines.append(line.rstrip("\n"))
                self._cond.notify_all()

    def send_console(self, cmd: str, wait_pattern: str | None = None, timeout: float = 10.0) -> str:
        assert self.proc is not None and self.proc.stdin is not None
        with self._lock:
            start_idx = len(self._lines)
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        if wait_pattern is None:
            time.sleep(0.1)
            with self._lock:
                return "\n".join(self._lines[start_idx:])

        regex = re.compile(wait_pattern)
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                for line in self._lines[start_idx:]:
                    if regex.search(line):
                        return "\n".join(self._lines[start_idx:])
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    self._cond.wait(timeout=min(remaining, 0.25))
        raise TimeoutError(
            f"Console command {cmd!r} did not produce {wait_pattern!r}. Output:\n"
            + "\n".join(self._lines[start_idx:])
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self.proc = None


class BrowserUser:
    """Minimal real CommonRoom browser HTTP+WS client for live end-to-end testing."""

    ORIGIN = f"{'http'}://localhost:5173"

    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.base_url = base_url
        self.username = username
        self.password = password
        self.http = httpx.AsyncClient(base_url=base_url, timeout=15.0)
        self.cookie_header = ""
        self.ws: Any = None
        self._req_id = 0
        self.rooms: dict[str, dict[str, Any]] = {}

    async def login(self) -> dict[str, Any]:
        resp = await self.http.post(
            "api/login",
            json={"username": self.username, "password": self.password},
            headers={"Origin": self.ORIGIN},
        )
        assert resp.status_code == 200, f"Login failed for {self.username}: {resp.status_code} {resp.text}"
        self.cookie_header = "; ".join(f"{k}={v}" for k, v in self.http.cookies.items())
        me = await self.http.get("api/me", headers={"Origin": self.ORIGIN})
        assert me.status_code == 200
        snap = me.json()
        for room in snap.get("rooms") or []:
            self.rooms[room["name"]] = room
        return snap

    async def connect_ws(self) -> None:
        http_prefix, ws_prefix = f"{'http'}://", f"{'ws'}://"
        ws_url = self.base_url.replace(http_prefix, ws_prefix, 1) + "ws?delta=1"
        self.ws = await websockets.connect(
            ws_url,
            additional_headers={
                "Cookie": self.cookie_header,
                "Origin": self.ORIGIN,
            },
        )
        # Drain initial snapshot frame.
        raw = await asyncio.wait_for(self.ws.recv(), timeout=10.0)
        frame = json.loads(raw)
        assert frame["kind"] == "snapshot"

    async def send_message(self, room_name: str, text: str, *, markdown: bool = True) -> dict[str, Any]:
        self._req_id += 1
        req_id = self._req_id
        await self.ws.send(
            json.dumps(
                {
                    "id": req_id,
                    "room": room_name,
                    "operation": {"kind": "send", "text": text},
                    "markdown": markdown,
                }
            )
        )
        return await self._wait_for_own_message(room_name, text)

    async def send_reply(
        self, room_name: str, target_msg_id: str, text: str, *, markdown: bool = True
    ) -> dict[str, Any]:
        self._req_id += 1
        req_id = self._req_id
        await self.ws.send(
            json.dumps(
                {
                    "id": req_id,
                    "room": room_name,
                    "operation": {"kind": "reply", "id": target_msg_id, "text": text},
                    "markdown": markdown,
                }
            )
        )
        return await self._wait_for_own_message(room_name, text)

    async def _wait_for_own_message(self, room_name: str, text: str) -> dict[str, Any]:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            hist = await self.get_history(room_name, limit=20)
            for msg in reversed(hist["messages"]):
                if msg["from"] == self.username and msg["text"] == text:
                    return msg
            await asyncio.sleep(0.05)
        raise TimeoutError(f"Sent message not observed in #{room_name}")

    async def get_history(self, room_name: str, limit: int = 50) -> dict[str, Any]:
        for _ in range(5):
            resp = await self.http.get(
                "api/history",
                params={"view": room_name, "limit": str(limit)},
                headers={"Origin": self.ORIGIN},
            )
            if resp.status_code == 409:
                await asyncio.sleep(0.05)
                continue
            assert resp.status_code == 200, resp.text
            return resp.json()
        raise AssertionError(f"Repeated 409 conflict fetching history for #{room_name}")

    async def get_bot_commands(self, conversation_id: str) -> dict[str, Any]:
        resp = await self.http.get(
            "api/bot-commands",
            params={"conversation_id": conversation_id},
            headers={"Origin": self.ORIGIN},
        )
        assert resp.status_code == 200, resp.text
        return resp.json()

    async def wait_for_reply_to(
        self,
        room_name: str,
        trigger_msg_id: str,
        bot_username: str = "translator",
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            hist = await self.get_history(room_name, limit=50)
            for msg in reversed(hist["messages"]):
                if (
                    msg["from"] == bot_username
                    and isinstance(msg.get("reply"), dict)
                    and msg["reply"].get("id") == trigger_msg_id
                ):
                    return msg
            await asyncio.sleep(0.1)
        raise TimeoutError(f"Timed out waiting for @{bot_username} reply to {trigger_msg_id} in #{room_name}")

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        await self.http.aclose()


def _make_config(
    *,
    chat_url: str,
    issuer_token: str,
    state_path: Path,
    model_dir: Path,
    worker_ttl: int = 86000,
    rotate_before: int = 14400,
) -> BotConfig:
    return BotConfig(
        chat_url=chat_url,
        bot_issuer_token=issuer_token,
        bot_token=None,
        bot_conversations=None,
        clear_stale_workers=False,
        worker_label="translator-test",
        worker_ttl_seconds=worker_ttl,
        worker_rotate_before_seconds=rotate_before,
        state_path=state_path,
        model_dir=model_dir,
        tokenizer_id=str(model_dir),
        device="auto",
        compute_type="auto",
        beam_size=2,
        batch_window_ms=20,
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


@pytest.mark.asyncio
async def test_live_commonroom_server_end_to_end(tmp_path: Path):
    chatd_bin = Path(os.environ.get("CHATD_BIN", str(DEFAULT_CHATD)))
    if not chatd_bin.is_file():
        pytest.skip(f"chatd binary not found at {chatd_bin}")
    if not DEFAULT_MODEL_DIR.is_dir():
        pytest.skip(f"Converted CTranslate2 model not found at {DEFAULT_MODEL_DIR}")

    port = _free_port()
    server = LiveChatd(chatd_bin, tmp_path / "chatd_data", port)
    server.start()

    alice = BrowserUser(server.url, "alice", "alicepass123")
    bob = BrowserUser(server.url, "bob", "bobpass123")
    state_path = tmp_path / "bot_state.json"

    try:
        # 1. Provision accounts, rooms, translator bot, and a second bot (for loop prevention test).
        server.send_console("/user new alice alicepass123 admin", wait_pattern="alice")
        server.send_console("/user new bob bobpass123 user", wait_pattern="bob")
        server.send_console("/room new general", wait_pattern="general")
        server.send_console("/room new dev", wait_pattern="dev")
        server.send_console("/room add alice #general", wait_pattern="alice")
        server.send_console("/room add bob #general", wait_pattern="bob")
        server.send_console("/room add alice #dev", wait_pattern="alice")
        server.send_console("/room add bob #dev", wait_pattern="bob")
        server.send_console("/bot new translator #general", wait_pattern="translator")
        server.send_console("/room add translator #dev", wait_pattern="translator")
        token_out = server.send_console("/bot token new translator issuer", wait_pattern=r"bot_[a-f0-9]{64}")
        issuer_token = _BOT_TOKEN_RE.search(token_out).group(0)

        server.send_console("/bot new otherbot #general", wait_pattern="otherbot")
        other_out = server.send_console("/bot token new otherbot issuer", wait_pattern=r"bot_[a-f0-9]{64}")
        other_issuer = _BOT_TOKEN_RE.search(other_out).group(0)

        await alice.login()
        await bob.login()
        await alice.connect_ws()
        await bob.connect_ws()
        general_id = alice.rooms["general"]["id"]

        # Seed a pre-existing mention BEFORE bot starts — bot must baseline at unread.through and NOT replay it!
        old_msg = await alice.send_message("general", "@translator This old mention must not be replayed.")

        # 2. Start translatorBot backed by the live CTranslate2 NLLB-200 engine (auto device).
        config = _make_config(
            chat_url=server.url,
            issuer_token=issuer_token,
            state_path=state_path,
            model_dir=DEFAULT_MODEL_DIR,
        )
        engine = TranslationEngine.from_config(config)
        bot = TranslatorBotClient(config, engine)
        stop_event = asyncio.Event()
        bot_task = asyncio.create_task(bot.run(stop_event=stop_event))

        try:
            # 3. Verify Bot API v2 command discovery from the browser's perspective!
            deadline = time.monotonic() + 15.0
            discovered_cmds: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                directory = await alice.get_bot_commands(general_id)
                for b in directory.get("bots", []):
                    if b["username"] == "translator" and b["commands"]:
                        discovered_cmds = b["commands"]
                        break
                if discovered_cmds:
                    break
                await asyncio.sleep(0.15)
            cmd_names = {c["name"] for c in discovered_cmds}
            assert {"/to", "/langs", "/detect", "/status", "/help"}.issubset(cmd_names), discovered_cmds

            # Verify pre-existing mention was NOT replied to.
            hist_now = await alice.get_history("general", limit=20)
            assert not any(
                m["from"] == "translator" and (m.get("reply") or {}).get("id") == old_msg["id"]
                for m in hist_now["messages"]
            )

            # 4. Whole-message reply (> 220 chars, exceeding the 160-char reply quote preview cap!)
            long_english = (
                "The distributed database migration finished ahead of schedule tonight with zero packet loss "
                "and consistent read replicas across all regions. Please verify that the backup retention "
                "policy is active and confirm that the pineapple umbrella arrived safely in Tokyo."
            )
            assert len(long_english) > 220
            orig_long = await alice.send_message("general", long_english)
            trig_long = await bob.send_reply("general", orig_long["id"], "@translator")
            rep_long = await alice.wait_for_reply_to("general", trig_long["id"])
            assert "[en → zh]" in rep_long["text"]
            assert _contains_cjk(rep_long["text"])
            # The end of the >220 char message ("Tokyo") is well past the 160-char reply preview cap!
            assert "东京" in rep_long["text"] or "東京" in rep_long["text"], rep_long["text"]

            # 5. Force HTTP /api/history?message_id=... lookup by clearing the bot's local tail cache!
            bot._conversations[general_id].by_id.clear()
            trig_hist = await alice.send_reply("general", orig_long["id"], "@translator ja")
            rep_hist = await alice.wait_for_reply_to("general", trig_hist["id"])
            assert "[en → ja]" in rep_hist["text"]
            assert _contains_kana(rep_hist["text"])
            assert "東京" in rep_hist["text"] or "トーキョー" in rep_hist["text"], rep_hist["text"]

            # 6. Selective quote in CommonRoom's exact selectionReplyMarkdown format!
            sel_quote = (
                f"> [alice](#message-{orig_long['id']}:{orig_long['sequence']}:0)\n"
                ">\n"
                "> Good evening\\, everyone\\! The weather is wonderful today\\.\n"
                "\n"
                "@translator \\/to ja"
            )
            trig_quote = await bob.send_message("general", sel_quote, markdown=True)
            rep_quote = await alice.wait_for_reply_to("general", trig_quote["id"])
            assert "[en → ja]" in rep_quote["text"]
            assert _contains_kana(rep_quote["text"]), rep_quote["text"]

            # 7. Syntax masking preservation end-to-end (code block, inline code, MD link/image, URL, @mention).
            proto = "https"
            docs_url = f"{proto}://example.invalid/docs/bots.md"
            guide_url = f"{proto}://example.invalid/guide"
            img_url = f"{proto}://example.invalid/diagram.png"
            syntax_msg = (
                f"Please check `cargo test --locked` and {docs_url} with @bob.\n"
                f"Reference: [guide]({guide_url}) and ![pic]({img_url})\n"
                "```python\nprint('keep_this_exact_code')\n```"
            )
            orig_syn = await alice.send_message("general", syntax_msg, markdown=True)
            trig_syn = await bob.send_reply("general", orig_syn["id"], "@translator zh")
            rep_syn = await alice.wait_for_reply_to("general", trig_syn["id"])
            assert "`cargo test --locked`" in rep_syn["text"], rep_syn["text"]
            assert docs_url in rep_syn["text"], rep_syn["text"]
            assert "@bob" in rep_syn["text"], rep_syn["text"]
            assert f"[guide]({guide_url})" in rep_syn["text"], rep_syn["text"]
            assert f"![pic]({img_url})" in rep_syn["text"], rep_syn["text"]
            assert "print('keep_this_exact_code')" in rep_syn["text"], rep_syn["text"]

            # 8. Built-in commands: /langs, /detect, /status, /help, inline /to fr.
            trig_langs = await alice.send_message("general", "@translator /langs")
            rep_langs = await alice.wait_for_reply_to("general", trig_langs["id"])
            assert "`en`" in rep_langs["text"] and "`ja`" in rep_langs["text"]

            trig_detect = await alice.send_message("general", "@translator /detect 今天天气真好，我们去公园散步吧。")
            rep_detect = await alice.wait_for_reply_to("general", trig_detect["id"])
            assert "`zh`" in rep_detect["text"], rep_detect["text"]

            trig_fr = await alice.send_message("general", "@translator /to fr Good morning, how are you today?")
            rep_fr = await alice.wait_for_reply_to("general", trig_fr["id"])
            assert "[en → fr]" in rep_fr["text"]
            assert any(w in rep_fr["text"].lower() for w in ("bonjour", "comment")), rep_fr["text"]

            # 9. Parallel burst across TWO rooms (#general and #dev) -> micro-batching!
            burst_prompts = [
                ("general", alice, "@translator /to zh Parallel test one: the server started quickly."),
                ("general", bob, "@translator /to en 并行测试二：今天下午两点召开技术评审会议。"),
                ("dev", alice, "@translator /to ja Parallel test three: please check the build logs."),
                ("dev", bob, "@translator /to de Parallel test four: memory usage stays very low."),
                ("general", alice, "@translator /to es Parallel test five: all unit tests passed cleanly."),
                ("dev", bob, "@translator /to ko Parallel test six: thank you for reviewing this change."),
                ("general", bob, "@translator /to zh Parallel test seven: latency is under one hundred milliseconds."),
                ("dev", alice, "@translator /to en 并行测试八：我们可以在本地显卡上高速批量翻译。"),
                ("general", alice, "@translator /to fr Parallel test nine: this message arrived concurrently."),
                ("dev", bob, "@translator /to zh Parallel test ten: WebSocket deltas keep traffic minimal."),
                ("general", bob, "@translator /to ja Parallel test eleven: checkpoints prevent duplicate replies."),
                ("dev", alice, "@translator /to zh Parallel test twelve: final parallel batch item."),
            ]
            sent_burst = await asyncio.gather(
                *[user.send_message(room, text) for room, user, text in burst_prompts]
            )
            burst_replies = await asyncio.gather(
                *[
                    alice.wait_for_reply_to(room, msg["id"], timeout=25.0)
                    for (room, _user, _text), msg in zip(burst_prompts, sent_burst)
                ]
            )
            assert len(burst_replies) == 12
            assert engine.stats.max_batch_seen >= 2, (
                f"Expected GPU micro-batching across parallel requests, max_batch_seen={engine.stats.max_batch_seen}"
            )

            # Check /status reports real device + batch stats!
            trig_status = await alice.send_message("general", "@translator /status")
            rep_status = await alice.wait_for_reply_to("general", trig_status["id"])
            assert any(tag in rep_status["text"].lower() for tag in ("cuda", "cpu"))
            assert "nllb-200-distilled-600M-ct2" in rep_status["text"]

            # 10. Bot-to-bot loop prevention: `otherbot` sends `@translator` -> translator ignores it!
            async with httpx.AsyncClient(base_url=server.url, timeout=10.0) as other_http:
                mint = await other_http.post(
                    "api/bot/credentials",
                    headers={"Authorization": f"Bearer {other_issuer}", "Bot-Api-Version": "2"},
                    json={
                        "label": "other-worker",
                        "expires": int(time.time()) + 3600,
                        "conversations": None,
                        "operations": ["read", "send"],
                    },
                )
                assert mint.status_code == 200, mint.text
                other_worker = mint.json()["token"]
                bot_send = await other_http.post(
                    "api/messages",
                    headers={
                        "Authorization": f"Bearer {other_worker}",
                        "Bot-Api-Version": "2",
                        "Idempotency-Key": "otherbot-loop-test-1",
                    },
                    json={"conversation_id": general_id, "text": "@translator Do not reply to another bot!"},
                )
                assert bot_send.status_code == 200, bot_send.text
                other_msg_id = bot_send.json()["message"]["id"]

            await asyncio.sleep(1.0)
            hist_after_bot = await alice.get_history("general", limit=20)
            assert not any(
                m["from"] == "translator" and (m.get("reply") or {}).get("id") == other_msg_id
                for m in hist_after_bot["messages"]
            ), "translator replied to another bot!"

            # 11. Atomic worker token rotation (`replace`) while running!
            old_cred_id = bot.tokens.current.credential_id
            rotated = await bot.tokens.rotate(force_fresh=False)
            assert rotated.credential_id != old_cred_id
            trig_rot = await alice.send_message("general", "@translator /to zh Token rotation still works!")
            rep_rot = await alice.wait_for_reply_to("general", trig_rot["id"])
            assert _contains_cjk(rep_rot["text"])

            # Count total translator replies in #general before restart.
            hist_pre_restart = await alice.get_history("general", limit=100)
            pre_restart_bot_msgs = [m for m in hist_pre_restart["messages"] if m["from"] == "translator"]
        finally:
            stop_event.set()
            await asyncio.wait_for(bot_task, timeout=15.0)

        # 12. Restart bot with the SAME persisted checkpoint -> must NOT replay old mentions,
        #     and MUST handle new mentions cleanly!
        assert state_path.is_file()
        config2 = _make_config(
            chat_url=server.url,
            issuer_token=issuer_token,
            state_path=state_path,
            model_dir=DEFAULT_MODEL_DIR,
        )
        engine2 = TranslationEngine.from_config(config2)
        bot2 = TranslatorBotClient(config2, engine2)
        stop_event2 = asyncio.Event()
        bot_task2 = asyncio.create_task(bot2.run(stop_event=stop_event2))
        try:
            await asyncio.sleep(1.0)
            hist_post_restart = await alice.get_history("general", limit=100)
            post_restart_bot_msgs = [m for m in hist_post_restart["messages"] if m["from"] == "translator"]
            assert len(post_restart_bot_msgs) == len(pre_restart_bot_msgs), "Bot replayed old mentions after restart!"

            trig_after = await alice.send_message("general", "@translator /to zh Restarted cleanly and ready!")
            rep_after = await alice.wait_for_reply_to("general", trig_after["id"])
            assert _contains_cjk(rep_after["text"])
        finally:
            stop_event2.set()
            await asyncio.wait_for(bot_task2, timeout=15.0)
    finally:
        await alice.close()
        await bob.close()
        server.stop()
