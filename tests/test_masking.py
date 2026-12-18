"""Unit tests for syntax masking/unmasking and message splitting/idempotency keys."""

from __future__ import annotations

import re

from translator_bot.bot_client import make_idempotency_key, split_message_parts
from translator_bot.engine import mask_text, unmask_text


def test_masking_preserves_code_urls_media_and_mentions():
    proto = "https"
    sample_url = f"{proto}://example.invalid/a/b?x=1"
    docs_url = f"{proto}://chat.example.invalid/docs/bots.md"
    original = (
        f"Hey @alice, check `cargo test --locked` and {sample_url}.\n"
        "Here is an image ![diagram](/api/media/550e8400-e29b-41d4-a716-446655440000/file)\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        f"See [the docs]({docs_url}) and literal {{0}}!"
    )
    masked = mask_text(original)
    assert masked.has_translatable_content()
    assert "@alice" not in masked.masked
    assert "cargo test" not in masked.masked
    assert sample_url not in masked.masked
    assert "/api/media/" not in masked.masked
    # Fenced code block stays verbatim for literal pass-through in chunk_text
    assert "```python\ndef add(a, b):\n    return a + b\n```" in masked.masked
    # Existing literal {0} must not collide with allocated placeholders
    assert 0 not in masked.spans

    # Simulate minor whitespace drift introduced by an NMT model around placeholders.
    first_idx = min(masked.spans)
    drifted = masked.masked.replace(f"{{{first_idx}}}", f"{{ {first_idx} }}")
    restored = unmask_text(drifted, masked.spans)
    assert restored == original


def test_masking_url_trailing_punctuation_stays_outside():
    proto = "https"
    url1 = f"{proto}://example.invalid/path_(1)"
    url2 = f"{proto}://example.invalid/test"
    original = f"Visit {url1}, then check {url2}."
    masked = mask_text(original)
    assert url1 in masked.spans.values()
    assert url2 in masked.spans.values()
    assert unmask_text(masked.masked, masked.spans) == original


def test_code_only_message_skips_translation():
    code_only = "```rust\nfn main() {}\n```"
    masked = mask_text(code_only)
    assert not masked.has_translatable_content()


def test_detection_text_ignores_english_code_and_urls():
    proto = "https"
    long_url = f"{proto}://example.invalid/very/long/english/url"
    msg = f"请看一下 `server/src/bots/socket.rs` 和 {long_url}"
    masked = mask_text(msg)
    det_text = masked.text_for_detection()
    assert "请看一下" in det_text
    assert "socket.rs" not in det_text
    assert long_url not in det_text


def test_split_message_parts_and_idempotency_keys():
    short = "hello"
    assert split_message_parts(short) == ["hello"]

    long_text = ("word " * 1200).strip()
    assert len(long_text) > 4000
    parts = split_message_parts(long_text)
    assert len(parts) == 2
    assert parts[0].startswith("[1/2] ")
    assert parts[1].startswith("[2/2] ")
    assert all(len(p) <= 4000 for p in parts)

    key_short = make_idempotency_key("room-1", "msg-2", 1)
    assert re.match(r"^[A-Za-z0-9._:-]{1,128}$", key_short)

    key_long = make_idempotency_key("r" * 90, "m" * 90, 2)
    assert len(key_long) <= 128
    assert re.match(r"^[A-Za-z0-9._:-]{1,128}$", key_long)
    assert key_long == make_idempotency_key("r" * 90, "m" * 90, 2)
