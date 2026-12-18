"""Unit tests for quote, reply, mention, and command parsing."""

from __future__ import annotations

from translator_bot.parser import (
    build_advertised_commands,
    extract_blockquote,
    parse_message,
    should_handle_message,
    strip_bot_mention,
    unescape_selection_literal,
)


def _msg(
    text: str,
    *,
    mentions: list[str] | None = None,
    reply: dict | None = None,
    author_id: str = "user-1",
    from_bot: bool = False,
) -> dict:
    return {
        "id": "msg-100",
        "from": "alice",
        "author_id": author_id,
        "text": text,
        "markdown": True,
        "edited": False,
        "time": 1700000000,
        "sequence": 10,
        "reply": reply,
        "mentions": mentions if mentions is not None else ["translator"],
        "reactions": {},
        "from_bot": from_bot,
    }


def test_should_handle_filters_self_and_other_bots():
    own = _msg("@translator hi", author_id="bot-1")
    assert not should_handle_message(own, bot_account_id="bot-1", bot_username="translator")

    other_bot = _msg("@translator hi", author_id="bot-2", from_bot=True)
    assert not should_handle_message(other_bot, bot_account_id="bot-1", bot_username="translator")
    assert should_handle_message(
        other_bot, bot_account_id="bot-1", bot_username="translator", ignore_bot_messages=False
    )

    no_mention = _msg("hello everyone", mentions=[])
    assert not should_handle_message(no_mention, bot_account_id="bot-1", bot_username="translator")

    valid = _msg("@Translator hello", mentions=["Translator"])
    assert should_handle_message(valid, bot_account_id="bot-1", bot_username="translator")


def test_whole_message_reply_default_and_explicit_target():
    reply = {"id": "orig-1", "from": "bob", "text": "Hello world", "sequence": 5}

    req = parse_message(_msg("@translator", reply=reply), "translator")
    assert req.action == "translate"
    assert req.reply_message_id == "orig-1"
    assert req.target_lang is None

    req_ja = parse_message(_msg("@translator ja", reply=reply), "translator")
    assert req_ja.action == "translate"
    assert req_ja.reply_message_id == "orig-1"
    assert req_ja.target_lang == "ja"

    req_to = parse_message(_msg("@translator /to zh-tw", reply=reply), "translator")
    assert req_to.action == "translate"
    assert req_to.reply_message_id == "orig-1"
    assert req_to.target_lang == "zh-tw"


def test_selective_quote_with_commonroom_literal_markdown():
    # Exact format emitted by web/src/features/conversation/selectionReply.ts
    text = (
        "> [alice](#message-m42:12:4)\n"
        ">\n"
        "> Hello\\, world\\! Check &#64;bob\\.\n"
        "> &#32;&#32;Second line\n"
        "\n"
        "@translator \\/to ja"
    )
    quoted, remaining, is_sel = extract_blockquote(text)
    assert is_sel is True
    assert quoted == "Hello, world! Check @bob.\n  Second line"
    assert remaining == "@translator /to ja"

    req = parse_message(_msg(text), "translator")
    assert req.action == "translate"
    assert req.source_text == "Hello, world! Check @bob.\n  Second line"
    assert req.target_lang == "ja"


def test_selective_quote_with_bare_mention_and_shorthand_lang():
    text = "> [bob](#message-abc:9)\n>\n> Bonjour tout le monde\\!\n\n@translator"
    req = parse_message(_msg(text), "translator")
    assert req.action == "translate"
    assert req.source_text == "Bonjour tout le monde!"
    assert req.target_lang is None

    text_de = "> [bob](#message-abc:9)\n>\n> Good morning\n\n@translator de"
    req_de = parse_message(_msg(text_de), "translator")
    assert req_de.action == "translate"
    assert req_de.source_text == "Good morning"
    assert req_de.target_lang == "de"


def test_inline_commands_and_edge_cases():
    assert parse_message(_msg("@translator /langs"), "translator").action == "langs"
    assert parse_message(_msg("@translator /status"), "translator").action == "status"
    assert parse_message(_msg("@translator /help"), "translator").action == "help"
    assert parse_message(_msg("@translator"), "translator").action == "usage"

    req_inline = parse_message(_msg("@translator /to fr Hello world!"), "translator")
    assert req_inline.action == "translate"
    assert req_inline.target_lang == "fr"
    assert req_inline.source_text == "Hello world!"

    req_direct = parse_message(_msg("@translator hi there friend"), "translator")
    # Must NOT misread "hi" as Hindi when used inline without /to!
    assert req_direct.action == "translate"
    assert req_direct.target_lang is None
    assert req_direct.source_text == "hi there friend"

    req_detect = parse_message(_msg("@translator /detect こんにちは"), "translator")
    assert req_detect.action == "detect"
    assert req_detect.source_text == "こんにちは"

    req_bad_lang = parse_message(_msg("@translator /to klingon hello"), "translator")
    assert req_bad_lang.action == "error"

    req_bare_lang = parse_message(_msg("@translator ja"), "translator")
    assert req_bare_lang.action == "error"


def test_strip_bot_mention_preserves_other_mentions():
    assert strip_bot_mention("@translator check @alice", "translator") == "check @alice"
    assert strip_bot_mention("foo@translator.com @translator ok", "translator") == "foo@translator.com ok"


def test_unescape_selection_literal():
    assert unescape_selection_literal("&#32;a\\+b\\=c &#64;user") == " a+b=c @user"


def test_advertised_commands_conform_to_bot_v2_schema_rules():
    commands = build_advertised_commands()
    assert len(commands) >= 4
    total_nodes = 0
    seen_roots = set()
    for cmd in commands:
        assert cmd["name"].startswith("/")
        assert cmd["name"] not in seen_roots
        seen_roots.add(cmd["name"])
        assert cmd["usage"] == cmd["name"] or cmd["usage"].startswith(cmd["name"] + " ")
        assert 1 <= len(cmd["description"].encode("utf-8")) <= 512
        total_nodes += 1
        seen_children = set()
        for sub in cmd.get("subcommands", []):
            assert not sub["name"].startswith("/")
            assert sub["name"] not in seen_children
            seen_children.add(sub["name"])
            expected_prefix = f"{cmd['name']} {sub['name']}"
            assert sub["usage"] == expected_prefix or sub["usage"].startswith(expected_prefix + " ")
            total_nodes += 1
    assert total_nodes <= 64
