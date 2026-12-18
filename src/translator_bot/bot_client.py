"""CommonRoom Bot API v2 client, token rotation supervisor, checkpoint store, and dispatcher."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urljoin, urlparse, urlunparse

import httpx
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from translator_bot.config import (
    BotConfig,
    format_supported_languages,
    language_display_name,
)
from translator_bot.engine import TranslationEngine
from translator_bot.parser import (
    build_advertised_commands,
    format_help,
    parse_message,
    should_handle_message,
)

logger = logging.getLogger(__name__)

_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_MAX_MESSAGE_CHARS = 4000
_SPLIT_CHUNK_CHARS = 3900
_TAIL_CACHE_LIMIT = 200


class BotApiError(Exception):
    """Typed Bot API v2 error response."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        retryable: bool,
        retry_after: float = 0.0,
    ) -> None:
        super().__init__(f"HTTP {status} [{code}]: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after


class SocketBaselineError(Exception):
    """Raised when a conversation delta does not match our local baseline."""


class IssuerAuthError(BotApiError):
    """Raised when the issuer token itself is rejected (401/403)."""


# ---------------------------------------------------------------------------
# Async rate limiter (token bucket)
# ---------------------------------------------------------------------------

class AsyncRateLimiter:
    """Sliding-window rate limiter keeping writes safely below 30 inputs / 10s."""

    def __init__(self, max_events: int, window_seconds: float = 10.0) -> None:
        self._max_events = max_events
        self._window = window_seconds
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            wait_for = 0.0
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self._window:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._max_events:
                    self._timestamps.append(now)
                    return
                wait_for = self._window - (now - self._timestamps[0]) + 0.02
            await asyncio.sleep(wait_for)


# ---------------------------------------------------------------------------
# Durable worker-local checkpoint (mode 0600, atomic rename)
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Persists account ID and per-conversation processed sequence cursors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.account_id: str | None = None
        self.cursors: dict[str, int] = {}
        self.revisions: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != 2:
            raise ValueError(f"Unsupported checkpoint format at {self.path}")
        acct = raw.get("account")
        if acct is not None and not isinstance(acct, str):
            raise ValueError("Invalid checkpoint account field.")
        cursors = raw.get("cursors", {})
        revisions = raw.get("revisions", {})
        if not isinstance(cursors, dict) or not isinstance(revisions, dict):
            raise ValueError("Invalid checkpoint cursors/revisions.")
        self.account_id = acct
        self.cursors = {str(k): int(v) for k, v in cursors.items()}
        self.revisions = {str(k): int(v) for k, v in revisions.items()}

    async def save(self) -> None:
        async with self._lock:
            self._save_sync()

    def _save_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        payload = json.dumps(
            {
                "version": 2,
                "account": self.account_id,
                "cursors": self.cursors,
                "revisions": self.revisions,
            },
            separators=(",", ":"),
        ) + "\n"
        tmp_path = self.path.with_name(f".{self.path.name}.{secrets.token_hex(6)}.tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
            os.chmod(self.path, 0o600)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


# ---------------------------------------------------------------------------
# Idempotency keys & message splitting
# ---------------------------------------------------------------------------

def make_idempotency_key(conversation_id: str, trigger_msg_id: str, part: int = 1) -> str:
    """Deterministic Bot API v2 Idempotency-Key (<= 128 ASCII chars)."""
    candidate = f"tr:{conversation_id}:{trigger_msg_id}:{part}"
    if len(candidate) <= 128 and _IDEMPOTENCY_KEY_RE.match(candidate):
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:32]
    return f"tr:{digest}:{part}"


def split_message_parts(text: str, max_chars: int = _MAX_MESSAGE_CHARS) -> list[str]:
    """Split text exceeding 4,000 Unicode chars into `[i/n] ...` parts."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunk_limit = min(_SPLIT_CHUNK_CHARS, max_chars - 24)
    raw_chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= chunk_limit:
            raw_chunks.append(remaining)
            break
        # Prefer splitting on a paragraph or line break, then whitespace.
        window = remaining[:chunk_limit]
        cut = window.rfind("\n\n")
        if cut < chunk_limit // 2:
            cut = window.rfind("\n")
        if cut < chunk_limit // 2:
            cut = window.rfind(" ")
        if cut < chunk_limit // 3:
            cut = chunk_limit
        raw_chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()

    total = len(raw_chunks)
    return [f"[{i}/{total}] {chunk}" for i, chunk in enumerate(raw_chunks, start=1)]


# ---------------------------------------------------------------------------
# Token Manager (issuer -> 24h expiring worker token + atomic rotation)
# ---------------------------------------------------------------------------

@dataclass
class WorkerCredential:
    token: str
    credential_id: str | None
    expires: int | None
    operations: frozenset[str]


class TokenManager:
    """Manages a static worker token or mints/rotates 24h worker tokens from an issuer token."""

    def __init__(self, config: BotConfig, http: httpx.AsyncClient) -> None:
        self._config = config
        self._http = http
        self._lock = asyncio.Lock()
        self._credential: WorkerCredential | None = None
        self._cleared_stale = False

    @property
    def uses_issuer(self) -> bool:
        return self._config.bot_issuer_token is not None

    @property
    def current(self) -> WorkerCredential | None:
        return self._credential

    def needs_rotation(self) -> bool:
        if not self.uses_issuer or self._credential is None or self._credential.expires is None:
            return False
        return time.time() >= (self._credential.expires - self._config.worker_rotate_before_seconds)

    def _issuer_headers(self) -> dict[str, str]:
        assert self._config.bot_issuer_token is not None
        return {
            "Authorization": f"Bearer {self._config.bot_issuer_token}",
            "Bot-Api-Version": "2",
        }

    def _url(self, rel: str) -> str:
        return urljoin(self._config.chat_url, rel)

    async def _parse_error(self, resp: httpx.Response) -> BotApiError:
        retry_after = 0.0
        raw_ra = resp.headers.get("retry-after")
        if raw_ra:
            try:
                retry_after = float(raw_ra)
            except ValueError:
                retry_after = 0.0
        try:
            body = resp.json()
            err = body.get("error", {}) if isinstance(body, dict) else {}
            return BotApiError(
                status=resp.status_code,
                code=str(err.get("code", "unavailable")),
                message=str(err.get("message", resp.reason_phrase or "Request failed")),
                retryable=bool(err.get("retryable", resp.status_code >= 500)),
                retry_after=retry_after,
            )
        except Exception:
            return BotApiError(
                status=resp.status_code,
                code="unavailable" if resp.status_code >= 500 else "invalid_request",
                message=resp.reason_phrase or "Request failed",
                retryable=resp.status_code >= 500,
                retry_after=retry_after,
            )

    async def ensure_token(self) -> WorkerCredential:
        async with self._lock:
            if self._credential is not None and not self.needs_rotation():
                return self._credential
            if not self.uses_issuer:
                assert self._config.bot_token is not None
                self._credential = WorkerCredential(
                    token=self._config.bot_token,
                    credential_id=None,
                    expires=None,
                    operations=frozenset({"read", "send", "activity"}),
                )
                return self._credential
            return await self._mint_locked(
                replace_id=self._credential.credential_id if self._credential else None
            )

    async def rotate(self, *, force_fresh: bool = False) -> WorkerCredential:
        async with self._lock:
            if not self.uses_issuer:
                assert self._config.bot_token is not None
                self._credential = WorkerCredential(
                    token=self._config.bot_token,
                    credential_id=None,
                    expires=None,
                    operations=frozenset({"read", "send", "activity"}),
                )
                return self._credential
            replace_id = None if force_fresh else (
                self._credential.credential_id if self._credential else None
            )
            return await self._mint_locked(replace_id=replace_id)

    def invalidate(self) -> None:
        """Drop the cached worker credential so the next ensure_token() mints a fresh one."""
        if self.uses_issuer:
            self._credential = None

    async def _discover_operations(self) -> list[str]:
        desired = ["read", "send", "activity"]
        resp = await self._http.get(
            self._url("api/bot/credentials/capabilities"),
            headers=self._issuer_headers(),
        )
        if not resp.is_success:
            err = await self._parse_error(resp)
            if err.status in (401, 403):
                raise IssuerAuthError(err.status, err.code, err.message, False, err.retry_after)
            raise err
        data = resp.json()
        available = set(data.get("operations", []))
        chosen = [op for op in desired if op in available]
        if "read" not in chosen or "send" not in chosen:
            raise RuntimeError(
                f"Bot account lacks required read/send operations (available={sorted(available)})."
            )
        return chosen

    async def _clear_all_workers(self) -> None:
        resp = await self._http.delete(
            self._url("api/bot/credentials"),
            headers=self._issuer_headers(),
        )
        if resp.is_success:
            revoked = resp.json().get("revoked", [])
            logger.info("Cleared %d stale worker credential(s).", len(revoked))
        else:
            err = await self._parse_error(resp)
            if err.status in (401, 403):
                raise IssuerAuthError(err.status, err.code, err.message, False, err.retry_after)
            logger.warning("Failed to clear stale workers: HTTP %d (%s)", err.status, err.code)

    async def _mint_locked(self, *, replace_id: str | None) -> WorkerCredential:
        if self._config.clear_stale_workers and not self._cleared_stale:
            await self._clear_all_workers()
            replace_id = None
            self._cleared_stale = True

        operations = await self._discover_operations()
        conversations: list[str] | None = (
            list(self._config.bot_conversations)
            if self._config.bot_conversations is not None
            else None
        )

        # Ordered mint attempts:
        # 1. Atomic replace with primary label (when rotating an existing worker).
        # 2. Fresh mint with primary label (if replace target was already revoked/expired).
        # 3. Fresh mint with a unique suffix (if a crashed process still owns the primary label).
        alt_label = f"{self._config.worker_label[:25]}-{secrets.token_hex(3)}"
        attempts: list[tuple[str, str | None]] = []
        if replace_id is not None:
            attempts.append((self._config.worker_label, replace_id))
        attempts.append((self._config.worker_label, None))
        attempts.append((alt_label, None))

        last_err: BotApiError | None = None
        for idx, (label, rep_id) in enumerate(attempts):
            expires = int(time.time()) + self._config.worker_ttl_seconds
            payload: dict[str, Any] = {
                "label": label,
                "expires": expires,
                "conversations": conversations,
                "operations": operations,
            }
            if rep_id is not None:
                payload["replace"] = rep_id

            resp = await self._http.post(
                self._url("api/bot/credentials"),
                headers={**self._issuer_headers(), "Content-Type": "application/json"},
                json=payload,
            )
            if resp.is_success:
                body = resp.json()
                cred = WorkerCredential(
                    token=body["token"],
                    credential_id=body["id"],
                    expires=int(body["expires"]),
                    operations=frozenset(operations),
                )
                self._credential = cred
                logger.info(
                    "Minted worker credential id=%s expires=%d ops=%s%s",
                    cred.credential_id,
                    cred.expires,
                    ",".join(sorted(cred.operations)),
                    " (rotated)" if rep_id else "",
                )
                return cred

            err = await self._parse_error(resp)
            if err.status in (401, 403):
                raise IssuerAuthError(err.status, err.code, err.message, False, err.retry_after)
            last_err = err

            has_more = idx + 1 < len(attempts)
            if rep_id is not None and err.code in ("not_found", "invalid_request") and has_more:
                logger.info(
                    "Previous worker credential %s unavailable (%s); falling back to fresh mint.",
                    rep_id,
                    err.code,
                )
                continue
            if rep_id is None and err.code in ("conflict", "invalid_request") and has_more:
                logger.info("Worker label %r unavailable (%s); retrying with unique suffix.", label, err.code)
                continue
            raise err

        assert last_err is not None
        raise last_err

    async def revoke_current(self) -> None:
        """Best-effort revoke our worker credential on graceful shutdown."""
        if not self.uses_issuer:
            return
        async with self._lock:
            cred = self._credential
            if cred is None or not cred.credential_id:
                return
            try:
                resp = await self._http.delete(
                    self._url(f"api/bot/credentials/{cred.credential_id}"),
                    headers=self._issuer_headers(),
                )
                if resp.is_success:
                    logger.info("Revoked worker credential id=%s on shutdown.", cred.credential_id)
            except Exception as exc:
                logger.debug("Ignoring shutdown revoke error: %s", exc)
            finally:
                self._credential = None


# ---------------------------------------------------------------------------
# Per-conversation sliding watermark & bounded tail cache
# ---------------------------------------------------------------------------

class _ConversationState:
    """Tracks recent messages and contiguous completion cursor for one conversation."""

    def __init__(self, conv_id: str, view: str, content_revision: int) -> None:
        self.id = conv_id
        self.view = view
        self.content_revision = content_revision
        self.unread: dict[str, Any] | None = None
        self.can_send: bool = True
        self.can_reply: bool = True
        # Tail messages sorted ascending by sequence
        self.tail: list[dict[str, Any]] = []
        # Bounded lookup table message_id -> message dict
        self.by_id: dict[str, dict[str, Any]] = {}
        self.id_order: deque[str] = deque()
        # Concurrency watermark tracking
        self.dispatched_seq: int = 0
        self.in_flight: set[int] = set()
        self.completed: set[int] = set()

    def remember_messages(self, messages: list[dict[str, Any]]) -> None:
        for msg in messages:
            mid = msg.get("id")
            if not isinstance(mid, str):
                continue
            if mid not in self.by_id:
                self.id_order.append(mid)
            self.by_id[mid] = msg
            while len(self.id_order) > _TAIL_CACHE_LIMIT:
                evicted = self.id_order.popleft()
                self.by_id.pop(evicted, None)

    def set_tail(self, messages: list[dict[str, Any]]) -> None:
        self.tail = sorted(messages, key=lambda m: int(m.get("sequence", 0)))
        self.remember_messages(self.tail)


# ---------------------------------------------------------------------------
# CommonRoom Bot API v2 Client
# ---------------------------------------------------------------------------

class TranslatorBotClient:
    """Full Bot API v2 client wiring WebSocket delta sync, GPU translation, and reliable sends."""

    def __init__(self, config: BotConfig, engine: TranslationEngine) -> None:
        self.config = config
        self.engine = engine
        self.checkpoint = CheckpointStore(config.state_path)
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            follow_redirects=False,
        )
        self.tokens = TokenManager(config, self._http)
        self._rate_limiter = AsyncRateLimiter(config.max_writes_per_10s, window_seconds=10.0)
        self._send_sem = asyncio.Semaphore(config.max_concurrent_sends)
        self._task_sem = asyncio.Semaphore(config.max_in_flight)

        self.account_id: str | None = None
        self.username: str = "translator"
        self._resume_token: str | None = None
        self._conversations: dict[str, _ConversationState] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._ws: Any = None
        self._ws_send_lock = asyncio.Lock()
        self._commands_registered = False

        # Activity refcount & refresh tasks per conversation
        self._activity_counts: dict[str, int] = {}
        self._activity_refreshers: dict[str, asyncio.Task[None]] = {}

        # Optional test/observability hook called after each completed reply
        self.on_reply_sent: Any = None

    def _url(self, rel: str) -> str:
        return urljoin(self.config.chat_url, rel)

    def _ws_url(self, resume: str | None = None) -> str:
        base = urlparse(self.config.chat_url)
        scheme = "wss" if base.scheme == "https" else "ws"
        path = base.path.rstrip("/") + "/ws"
        params = {"delta": "1"}
        if resume:
            params["resume"] = resume
        return urlunparse((scheme, base.netloc, path, "", urlencode(params), ""))

    async def _api_request(
        self,
        method: str,
        rel_path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        is_write: bool = False,
        max_attempts: int = 5,
    ) -> dict[str, Any]:
        """Execute an authenticated Bot API v2 HTTP request with retries & rate limiting."""
        url = self._url(rel_path)
        for attempt in range(max_attempts):
            cred = await self.tokens.ensure_token()
            headers = {
                "Authorization": f"Bearer {cred.token}",
                "Bot-Api-Version": "2",
            }
            if json_body is not None:
                headers["Content-Type"] = "application/json"
            if idempotency_key is not None:
                headers["Idempotency-Key"] = idempotency_key

            if is_write:
                await self._rate_limiter.acquire()

            try:
                if is_write:
                    async with self._send_sem:
                        resp = await self._http.request(
                            method, url, params=params, json=json_body, headers=headers
                        )
                else:
                    resp = await self._http.request(
                        method, url, params=params, json=json_body, headers=headers
                    )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt + 1 >= max_attempts:
                    raise
                delay = min(2.0 ** attempt, 16.0)
                logger.warning("HTTP %s %s transport error (%s); retrying in %.1fs", method, rel_path, type(exc).__name__, delay)
                await asyncio.sleep(delay)
                continue

            if resp.is_success:
                return resp.json()

            err = await self.tokens._parse_error(resp)

            # Re-mint worker token once on 401 if supervised by an issuer token.
            if err.status == 401 and self.tokens.uses_issuer and attempt == 0:
                logger.warning("Worker token rejected (401); minting replacement credential.")
                await self.tokens.rotate(force_fresh=True)
                continue

            retryable_error = (
                err.retryable
                and err.code != "idempotency_capacity"
                and (method == "GET" or idempotency_key is not None)
            )
            if not retryable_error or attempt + 1 >= max_attempts:
                raise err

            delay = max(err.retry_after, min(2.0 ** attempt, 16.0))
            logger.warning(
                "HTTP %s %s failed (%d %s); retrying in %.1fs",
                method,
                rel_path,
                err.status,
                err.code,
                delay,
            )
            await asyncio.sleep(delay)

        raise RuntimeError("Unreachable retry loop exit")

    async def fetch_me(self) -> dict[str, Any]:
        return await self._api_request("GET", "api/me")

    async def fetch_history(
        self,
        conversation_id: str,
        *,
        after: int | None = None,
        message_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"conversation_id": conversation_id, "limit": str(limit)}
        if after is not None:
            params["after"] = str(after)
        if message_id is not None:
            params["message_id"] = message_id
        return await self._api_request("GET", "api/history", params=params)

    async def send_message(
        self,
        conversation_id: str,
        text: str,
        *,
        reply_to: str | None = None,
        markdown: bool = True,
        idempotency_key: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "conversation_id": conversation_id,
            "text": text,
            "markdown": markdown,
        }
        if reply_to is not None:
            payload["reply_to"] = reply_to
        return await self._api_request(
            "POST",
            "api/messages",
            json_body=payload,
            idempotency_key=idempotency_key,
            is_write=True,
        )

    async def send_reply(
        self,
        conversation_id: str,
        trigger_msg_id: str,
        text: str,
        *,
        markdown: bool = True,
        can_reply: bool = True,
    ) -> list[dict[str, Any]]:
        """Send a reply (splitting into [i/n] parts if > 4,000 Unicode chars)."""
        parts = split_message_parts(text)
        responses: list[dict[str, Any]] = []
        reply_target = trigger_msg_id if can_reply else None

        for idx, part in enumerate(parts, start=1):
            key = make_idempotency_key(conversation_id, trigger_msg_id, part=idx)
            try:
                res = await self.send_message(
                    conversation_id,
                    part,
                    reply_to=reply_target,
                    markdown=markdown,
                    idempotency_key=key,
                )
                responses.append(res)
            except BotApiError as err:
                # If the replied-to message was retracted before we sent, retry once without reply_to
                # using a distinct key, or skip if the conversation itself is gone.
                if err.code in ("not_found", "message_gone") and reply_target is not None:
                    logger.warning(
                        "Reply target gone in conv=%s msg=%s (%s); skipping reply.",
                        conversation_id,
                        trigger_msg_id,
                        err.code,
                    )
                    return responses
                if err.code in ("forbidden", "idempotency_conflict"):
                    logger.warning(
                        "Send rejected in conv=%s msg=%s (%s).",
                        conversation_id,
                        trigger_msg_id,
                        err.code,
                    )
                    return responses
                raise
        if self.on_reply_sent is not None:
            self.on_reply_sent(conversation_id, trigger_msg_id, responses)
        return responses

    # ------------------------------------------------------------------
    # WebSocket control frames (command discovery + transient activity)
    # ------------------------------------------------------------------

    async def _ws_send(self, frame: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        encoded = json.dumps(frame, separators=(",", ":"))
        async with self._ws_send_lock:
            if self._ws is ws:
                try:
                    await ws.send(encoded)
                except Exception as exc:
                    logger.debug("Ignoring WS send error for kind=%s: %s", frame.get("kind"), exc)

    async def _register_commands_if_needed(self) -> None:
        if self._commands_registered:
            return
        self._commands_registered = True
        await self._ws_send({"kind": "commands_ready"})
        logger.debug("Sent commands_ready on WebSocket.")

    async def _handle_commands_request(self, frame: dict[str, Any]) -> None:
        req_id = frame.get("id")
        if not isinstance(req_id, str):
            return
        commands = build_advertised_commands()
        await self._ws_send(
            {
                "kind": "commands_response",
                "id": req_id,
                "commands": commands,
            }
        )
        logger.debug(
            "Published %d commands for conversation=%s",
            len(commands),
            frame.get("conversation_id"),
        )

    def _can_send_activity(self) -> bool:
        cred = self.tokens.current
        return cred is not None and "activity" in cred.operations

    async def _begin_activity(self, conversation_id: str) -> None:
        if not self._can_send_activity():
            return
        count = self._activity_counts.get(conversation_id, 0) + 1
        self._activity_counts[conversation_id] = count
        if count == 1:
            await self._ws_send(
                {
                    "kind": "activity",
                    "conversation_id": conversation_id,
                    "state": "working",
                }
            )
            self._activity_refreshers[conversation_id] = asyncio.create_task(
                self._activity_heartbeat(conversation_id)
            )

    async def _end_activity(self, conversation_id: str) -> None:
        if not self._can_send_activity():
            return
        count = self._activity_counts.get(conversation_id, 0) - 1
        if count > 0:
            self._activity_counts[conversation_id] = count
            return
        self._activity_counts.pop(conversation_id, None)
        refresher = self._activity_refreshers.pop(conversation_id, None)
        if refresher is not None:
            refresher.cancel()
        await self._ws_send(
            {
                "kind": "activity",
                "conversation_id": conversation_id,
                "state": "idle",
            }
        )

    async def _activity_heartbeat(self, conversation_id: str) -> None:
        try:
            while True:
                await asyncio.sleep(20.0)
                if self._activity_counts.get(conversation_id, 0) <= 0:
                    return
                await self._ws_send(
                    {
                        "kind": "activity",
                        "conversation_id": conversation_id,
                        "state": "working",
                    }
                )
        except asyncio.CancelledError:
            return

    # ------------------------------------------------------------------
    # Snapshot & Delta Sync
    # ------------------------------------------------------------------

    async def _apply_snapshot(self, snapshot: dict[str, Any]) -> None:
        account = snapshot["account"]
        acct_id = str(account["id"])
        self.username = str(account["username"])

        if self.checkpoint.account_id and self.checkpoint.account_id != acct_id:
            raise RuntimeError(
                f"Checkpoint at {self.checkpoint.path} belongs to another account "
                f"({self.checkpoint.account_id} != {acct_id})."
            )
        self.account_id = acct_id
        self.checkpoint.account_id = acct_id

        # Extract initial tails from rooms and direct messages.
        tails: dict[str, list[dict[str, Any]]] = {}
        for room in snapshot.get("rooms") or []:
            rid = room.get("id")
            if isinstance(rid, str):
                tails[rid] = list(room.get("messages") or [])
        private_access = snapshot.get("private_access") or {}
        for entry in private_access.values():
            pid = entry.get("id") if isinstance(entry, dict) else None
            if isinstance(pid, str):
                tails.setdefault(pid, [])
        for msg in snapshot.get("direct") or []:
            pid = msg.get("private_id")
            if isinstance(pid, str):
                tails.setdefault(pid, []).append(msg)

        resume = snapshot.get("resume")
        self._resume_token = resume if isinstance(resume, str) else None

        live_ids: set[str] = set()
        for conv_data in snapshot.get("conversations") or []:
            conv_id = str(conv_data["id"])
            live_ids.add(conv_id)
            view = str(conv_data.get("view") or conv_id)
            rev = int(conv_data.get("content_revision", 0))
            perms = conv_data.get("permissions") or {}
            unread = conv_data.get("unread")

            state = self._conversations.get(conv_id)
            if state is None:
                state = _ConversationState(conv_id, view, rev)
                self._conversations[conv_id] = state
            else:
                state.view = view
                state.content_revision = rev
            state.unread = unread
            state.can_send = bool(perms.get("send", False))
            state.can_reply = bool(perms.get("reply", False))

            if conv_id in tails:
                state.set_tail(tails[conv_id])

            await self._sync_conversation(state)

        # Clean up conversations we no longer have access to.
        stale = [cid for cid in self._conversations if cid not in live_ids]
        for cid in stale:
            self._conversations.pop(cid, None)
        for cid in list(self.checkpoint.cursors):
            if cid not in live_ids:
                self.checkpoint.cursors.pop(cid, None)
                self.checkpoint.revisions.pop(cid, None)

        await self.checkpoint.save()

    async def _apply_conversation_frame(self, frame: dict[str, Any]) -> None:
        conv_id = str(frame["id"])
        state = self._conversations.get(conv_id)
        if state is None:
            raise SocketBaselineError(f"Conversation frame for unknown id={conv_id}")

        unread = frame["unread"]
        new_rev = int(unread["revision"])
        if state.unread is not None and new_rev <= state.content_revision:
            return

        if frame["kind"] == "conversation_delta":
            base_rev = int(frame["base_revision"])
            if base_rev != state.content_revision:
                raise SocketBaselineError(
                    f"Delta base_revision mismatch for conv={conv_id}: "
                    f"expected {state.content_revision}, got {base_rev}"
                )
            by_seq = {int(m["sequence"]): m for m in state.tail}
            for seq in frame.get("removed") or []:
                by_seq.pop(int(seq), None)
            for msg in frame.get("upsert") or []:
                by_seq[int(msg["sequence"])] = msg
            messages = list(by_seq.values())
        else:
            messages = list(frame.get("messages") or [])

        self._resume_token = None
        state.view = str(frame.get("view") or state.view)
        state.unread = unread
        state.content_revision = new_rev
        state.set_tail(messages)

        await self._sync_conversation(state)

    async def _sync_conversation(self, state: _ConversationState) -> None:
        unread = state.unread
        if unread is None:
            # Server reported unavailable unread metadata; defer without resetting checkpoint.
            return

        through = int(unread["through"])
        oldest = int(unread["oldest"])
        revision = int(unread["revision"])

        if state.id not in self.checkpoint.cursors:
            # First sight: baseline at unread.through so we never replay old mentions.
            self.checkpoint.cursors[state.id] = through
            self.checkpoint.revisions[state.id] = revision
            state.dispatched_seq = through
            await self.checkpoint.save()
            return

        saved_cursor = self.checkpoint.cursors[state.id]
        if state.dispatched_seq < saved_cursor:
            state.dispatched_seq = saved_cursor

        high_water = state.dispatched_seq
        if through <= high_water:
            self.checkpoint.revisions[state.id] = revision
            return

        # Check if our in-memory tail covers everything after high_water.
        tail = state.tail
        tail_covers = (
            bool(tail)
            and (
                any(int(m["sequence"]) == high_water for m in tail)
                or int(tail[0]["sequence"]) <= max(oldest, high_water + 1)
            )
            and int(tail[-1]["sequence"]) >= through
        )

        if tail_covers:
            new_messages = [m for m in tail if int(m["sequence"]) > high_water]
            await self._dispatch_messages(state, new_messages)
        else:
            # Paginate ascending history from high_water.
            after = high_water
            while True:
                page = await self.fetch_history(state.id, after=after, limit=100)
                if page.get("conversation_id") != state.id:
                    raise RuntimeError("History conversation_id mismatch.")
                msgs = list(page.get("messages") or [])
                state.remember_messages(msgs)
                if msgs:
                    await self._dispatch_messages(state, msgs)
                    next_after = int(msgs[-1]["sequence"])
                    if next_after <= after:
                        break
                    after = next_after
                if not page.get("has_after"):
                    break

        self.checkpoint.revisions[state.id] = revision

    async def _dispatch_messages(
        self,
        state: _ConversationState,
        messages: list[dict[str, Any]],
    ) -> None:
        assert self.account_id is not None
        advanced_immediately = False

        for msg in messages:
            seq = int(msg["sequence"])
            if seq <= state.dispatched_seq:
                continue
            state.dispatched_seq = seq

            if not state.can_send or not should_handle_message(
                msg,
                bot_account_id=self.account_id,
                bot_username=self.username,
                ignore_bot_messages=self.config.ignore_bot_messages,
            ):
                state.completed.add(seq)
                if self._advance_cursor(state):
                    advanced_immediately = True
                continue

            state.in_flight.add(seq)
            task = asyncio.create_task(self._process_trigger(state, msg, seq))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        if advanced_immediately:
            await self.checkpoint.save()

    def _advance_cursor(self, state: _ConversationState) -> bool:
        """Advance persisted cursor through all contiguous completed sequences."""
        current = self.checkpoint.cursors.get(state.id, 0)
        # Cannot advance past the smallest in-flight sequence.
        min_in_flight = min(state.in_flight) if state.in_flight else None
        eligible = [
            seq for seq in state.completed
            if seq > current and (min_in_flight is None or seq < min_in_flight)
        ]
        if not eligible:
            return False
        new_cursor = max(eligible)
        self.checkpoint.cursors[state.id] = new_cursor
        state.completed = {s for s in state.completed if s > new_cursor}
        return True

    # ------------------------------------------------------------------
    # Message Processing (runs concurrently across requests -> GPU batcher)
    # ------------------------------------------------------------------

    async def _resolve_replied_text(
        self,
        state: _ConversationState,
        reply_message_id: str,
        reply_preview_text: str | None,
    ) -> str | None:
        """Fetch full text of the replied-to message (cache first, then /api/history)."""
        cached = state.by_id.get(reply_message_id)
        if cached is not None and isinstance(cached.get("text"), str):
            return cached["text"]

        try:
            page = await self.fetch_history(
                state.id,
                message_id=reply_message_id,
                limit=1,
            )
            msgs = page.get("messages") or []
            state.remember_messages(msgs)
            for msg in msgs:
                if msg.get("id") == reply_message_id and isinstance(msg.get("text"), str):
                    return msg["text"]
            if msgs and isinstance(msgs[0].get("text"), str):
                return msgs[0]["text"]
        except BotApiError as err:
            if err.code not in ("not_found", "message_gone"):
                raise
            logger.info(
                "Original replied message %s unavailable in conv=%s (%s); using preview.",
                reply_message_id,
                state.id,
                err.code,
            )

        if reply_preview_text:
            return reply_preview_text
        return None

    async def _process_trigger(
        self,
        state: _ConversationState,
        message: dict[str, Any],
        seq: int,
    ) -> None:
        msg_id = str(message["id"])
        async with self._task_sem:
            try:
                parsed = parse_message(message, self.username)
                reply_text: str | None = None

                if parsed.action == "langs":
                    reply_text = format_supported_languages(
                        self.config.default_primary,
                        self.config.default_secondary,
                    )
                elif parsed.action == "help":
                    reply_text = format_help(
                        self.username,
                        self.config.default_primary,
                        self.config.default_secondary,
                    )
                elif parsed.action == "usage":
                    reply_text = format_help(
                        self.username,
                        self.config.default_primary,
                        self.config.default_secondary,
                    )
                elif parsed.action == "status":
                    st = self.engine.stats
                    uptime_s = int(time.monotonic() - st.started_at)
                    reply_text = (
                        f"**Translator Status**\n"
                        f"- **Model:** `{self.engine.model_label}` on `{self.engine.device_label}`\n"
                        f"- **Default pair:** `{self.config.default_primary}` ↔ `{self.config.default_secondary}`\n"
                        f"- **Requests:** {st.total_requests} ({st.total_chunks} chunks in {st.total_batches} batches, "
                        f"max batch {st.max_batch_seen}, avg {st.avg_batch_ms:.1f} ms/batch)\n"
                        f"- **Uptime:** {uptime_s}s"
                    )
                elif parsed.action == "error":
                    reply_text = parsed.error_message or "Invalid translator command."
                elif parsed.action in ("detect", "translate"):
                    source_text = parsed.source_text
                    if source_text is None and parsed.reply_message_id is not None:
                        source_text = await self._resolve_replied_text(
                            state,
                            parsed.reply_message_id,
                            parsed.reply_preview_text,
                        )
                    if not source_text or not source_text.strip():
                        reply_text = "Could not find text in the referenced message to translate."
                    elif parsed.action == "detect":
                        code, conf = self.engine.detect_language(source_text)
                        name = language_display_name(code)
                        reply_text = f"Detected language: **{name}** (`{code}`, {conf * 100:.0f}% confidence)."
                    else:
                        await self._begin_activity(state.id)
                        try:
                            result = await self.engine.translate(
                                source_text,
                                target_lang=parsed.target_lang,
                            )
                        finally:
                            await self._end_activity(state.id)

                        if result.skipped_same_language:
                            tgt_name = language_display_name(result.target_lang)
                            reply_text = (
                                f"Text is already in **{tgt_name}** (`{result.target_lang}`):\n"
                                f"{result.text}"
                            )
                        elif self.config.show_language_tag:
                            reply_text = f"*[{result.source_lang} → {result.target_lang}]*\n{result.text}"
                        else:
                            reply_text = result.text

                if reply_text:
                    await self.send_reply(
                        state.id,
                        msg_id,
                        reply_text,
                        markdown=True,
                        can_reply=state.can_reply,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "Failed handling trigger conv=%s msg=%s seq=%d: %s",
                    state.id,
                    msg_id,
                    seq,
                    type(exc).__name__,
                )
            finally:
                state.in_flight.discard(seq)
                state.completed.add(seq)
                if self._advance_cursor(state):
                    try:
                        await self.checkpoint.save()
                    except Exception as save_exc:
                        logger.error("Failed saving checkpoint: %s", save_exc)

    # ------------------------------------------------------------------
    # Main supervisor loop (HTTP baseline + WebSocket delta + 24h rotation)
    # ------------------------------------------------------------------

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Run the bot until stop_event is set or cancelled."""
        stop_event = stop_event or asyncio.Event()
        self.checkpoint.load()
        self.engine.start()

        backoff = 1.0
        try:
            while not stop_event.is_set():
                try:
                    cred = await self.tokens.ensure_token()
                    snapshot = await self.fetch_me()
                    await self._apply_snapshot(snapshot)
                    if stop_event.is_set():
                        break

                    ws_url = self._ws_url(resume=self._resume_token)
                    headers = {
                        "Authorization": f"Bearer {cred.token}",
                        "Bot-Api-Version": "2",
                    }
                    logger.info("Connecting WebSocket to %s", self.config.chat_url)
                    async with websockets.connect(
                        ws_url,
                        additional_headers=headers,
                        open_timeout=15.0,
                        close_timeout=5.0,
                        max_size=8 * 1024 * 1024,
                        ping_interval=None,  # Server pings every 25s; library auto-pongs.
                    ) as ws:
                        self._ws = ws
                        self._commands_registered = False
                        backoff = 1.0
                        logger.info(
                            "Connected as @%s (account=%s, conversations=%d).",
                            self.username,
                            self.account_id,
                            len(self._conversations),
                        )

                        await self._ws_loop(ws, stop_event)

                except asyncio.CancelledError:
                    raise
                except IssuerAuthError as exc:
                    raise RuntimeError(
                        f"BOT_ISSUER_TOKEN rejected by server (HTTP {exc.status} {exc.code}): {exc.message}"
                    ) from exc
                except InvalidStatus as exc:
                    status = exc.response.status_code
                    logger.warning("WebSocket upgrade rejected with HTTP %d.", status)
                    if status == 401 and self.tokens.uses_issuer:
                        self.tokens.invalidate()
                        self._resume_token = None
                        backoff = 1.0
                    elif status in (401, 403):
                        raise RuntimeError(f"Bot authentication/access denied (HTTP {status}).") from exc
                except BotApiError as exc:
                    logger.warning("Bot API error (%d %s): %s", exc.status, exc.code, exc.message)
                    if exc.status == 401 and self.tokens.uses_issuer:
                        self.tokens.invalidate()
                        self._resume_token = None
                        backoff = 1.0
                    elif not exc.retryable and exc.code not in ("not_found", "forbidden"):
                        raise
                except SocketBaselineError as exc:
                    logger.info("Resyncing WebSocket baseline: %s", exc)
                    self._resume_token = None
                    backoff = 0.5
                except (ConnectionClosed, OSError, httpx.HTTPError) as exc:
                    if not stop_event.is_set():
                        logger.warning("Connection lost (%s); reconnecting in %.1fs.", type(exc).__name__, backoff)
                finally:
                    self._ws = None
                    self._commands_registered = False

                if stop_event.is_set():
                    break
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 30.0)
        finally:
            await self.close()

    async def _ws_loop(self, ws: Any, stop_event: asyncio.Event) -> None:
        stop_waiter = asyncio.create_task(stop_event.wait())
        recv_task: asyncio.Task[Any] | None = None
        try:
            while not stop_event.is_set():
                # Check if proactive 24h worker credential rotation is due.
                if self.tokens.needs_rotation():
                    logger.info("Worker credential approaching expiry; rotating atomically.")
                    if recv_task is not None and not recv_task.done():
                        recv_task.cancel()
                        try:
                            await recv_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        recv_task = None
                    await self.tokens.rotate(force_fresh=False)
                    self._resume_token = None
                    await ws.close(code=1000, reason="credential rotation")
                    return

                if recv_task is None:
                    recv_task = asyncio.create_task(ws.recv())

                done, _ = await asyncio.wait(
                    {recv_task, stop_waiter},
                    timeout=30.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_waiter in done:
                    await ws.close(code=1000, reason="shutdown")
                    return

                if recv_task not in done:
                    # 30s wake-up tick: keep recv_task alive so no incoming frame can be dropped.
                    continue

                raw = recv_task.result()
                recv_task = None
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                frame = json.loads(raw)
                kind = frame.get("kind")

                if kind == "snapshot":
                    await self._apply_snapshot(frame)
                    await self._register_commands_if_needed()
                elif kind == "resumed":
                    await self._register_commands_if_needed()
                elif kind in ("conversation", "conversation_delta"):
                    await self._apply_conversation_frame(frame)
                elif kind == "commands_request":
                    await self._handle_commands_request(frame)
                elif kind == "error":
                    err = frame.get("error") or {}
                    logger.warning(
                        "Server socket error id=%s code=%s retryable=%s",
                        frame.get("id"),
                        err.get("code"),
                        err.get("retryable"),
                    )
                elif kind in ("config_ack", "presence", "read", "bot_commands", "activity", "interrupt"):
                    pass
                else:
                    logger.debug("Ignoring unknown socket frame kind=%r", kind)
        finally:
            if recv_task is not None and not recv_task.done():
                recv_task.cancel()
                try:
                    await recv_task
                except (asyncio.CancelledError, Exception):
                    pass
            stop_waiter.cancel()
            try:
                await stop_waiter
            except asyncio.CancelledError:
                pass

    async def close(self) -> None:
        """Wait briefly for in-flight replies, cancel refreshers, revoke worker token, close HTTP."""
        for refresher in list(self._activity_refreshers.values()):
            refresher.cancel()
        self._activity_refreshers.clear()

        if self._tasks:
            logger.info("Draining %d in-flight translation task(s)...", len(self._tasks))
            done, pending = await asyncio.wait(self._tasks, timeout=15.0)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        await self.tokens.revoke_current()
        await self._http.aclose()
        self.engine.close()
