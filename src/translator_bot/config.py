"""Configuration and language mapping for Translator Bot."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class LanguageSpec:
    """Canonical language entry mapping short codes <-> NLLB FLORES-200 <-> Lingua."""

    code: str
    flores: str
    name: str
    lingua: str | None = None
    aliases: tuple[str, ...] = ()
    featured: bool = False


LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec("en", "eng_Latn", "English", "ENGLISH", ("eng", "english"), featured=True),
    LanguageSpec(
        "zh",
        "zho_Hans",
        "Chinese (Simplified)",
        "CHINESE",
        ("zh-cn", "zh-hans", "cn", "zho", "chs", "chinese"),
        featured=True,
    ),
    LanguageSpec(
        "zh-tw",
        "zho_Hant",
        "Chinese (Traditional)",
        None,
        ("zh-hant", "zh-hk", "tw", "cht"),
        featured=True,
    ),
    LanguageSpec("ja", "jpn_Jpan", "Japanese", "JAPANESE", ("jp", "jpn", "japanese"), featured=True),
    LanguageSpec("ko", "kor_Hang", "Korean", "KOREAN", ("kr", "kor", "korean"), featured=True),
    LanguageSpec("es", "spa_Latn", "Spanish", "SPANISH", ("spa", "spanish"), featured=True),
    LanguageSpec("fr", "fra_Latn", "French", "FRENCH", ("fra", "fre", "french"), featured=True),
    LanguageSpec("de", "deu_Latn", "German", "GERMAN", ("deu", "ger", "german"), featured=True),
    LanguageSpec("ru", "rus_Cyrl", "Russian", "RUSSIAN", ("rus", "russian"), featured=True),
    LanguageSpec("pt", "por_Latn", "Portuguese", "PORTUGUESE", ("por", "portuguese"), featured=True),
    LanguageSpec("it", "ita_Latn", "Italian", "ITALIAN", ("ita", "italian"), featured=True),
    LanguageSpec("ar", "arb_Arab", "Arabic", "ARABIC", ("ara", "arb", "arabic"), featured=True),
    LanguageSpec("hi", "hin_Deva", "Hindi", "HINDI", ("hin", "hindi")),
    LanguageSpec("vi", "vie_Latn", "Vietnamese", "VIETNAMESE", ("vie", "vietnamese")),
    LanguageSpec("th", "tha_Thai", "Thai", "THAI", ("tha", "thai")),
    LanguageSpec("id", "ind_Latn", "Indonesian", "INDONESIAN", ("ind", "indonesian")),
    LanguageSpec("nl", "nld_Latn", "Dutch", "DUTCH", ("nld", "dut", "dutch")),
    LanguageSpec("pl", "pol_Latn", "Polish", "POLISH", ("pol", "polish")),
    LanguageSpec("tr", "tur_Latn", "Turkish", "TURKISH", ("tur", "turkish")),
    LanguageSpec("uk", "ukr_Cyrl", "Ukrainian", "UKRAINIAN", ("ukr", "ukrainian")),
    LanguageSpec("sv", "swe_Latn", "Swedish", "SWEDISH", ("swe", "swedish")),
    LanguageSpec("cs", "ces_Latn", "Czech", "CZECH", ("ces", "cze", "czech")),
    LanguageSpec("he", "heb_Hebr", "Hebrew", "HEBREW", ("heb", "hebrew")),
    LanguageSpec("fa", "pes_Arab", "Persian", "PERSIAN", ("fas", "pes", "persian", "farsi")),
)

BY_CODE: dict[str, LanguageSpec] = {lang.code: lang for lang in LANGUAGES}
BY_FLORES: dict[str, LanguageSpec] = {lang.flores: lang for lang in LANGUAGES}
BY_LINGUA: dict[str, LanguageSpec] = {
    lang.lingua: lang for lang in LANGUAGES if lang.lingua is not None
}

_ALIAS_MAP: dict[str, LanguageSpec] = {}
for _lang in LANGUAGES:
    _ALIAS_MAP[_lang.code.lower()] = _lang
    _ALIAS_MAP[_lang.flores.lower()] = _lang
    for _alias in _lang.aliases:
        _ALIAS_MAP[_alias.lower()] = _lang

_FLORES_RE = re.compile(r"^[a-z]{3}_[A-Z][a-z]{3}$")


def resolve_language(raw: str) -> tuple[str, str] | None:
    """Resolve a user language token to (short_code, flores_code), or None if unknown."""
    token = raw.strip().replace("_", "-")
    if not token:
        return None
    lower = token.lower()
    spec = _ALIAS_MAP.get(lower)
    if spec is not None:
        return spec.code, spec.flores
    # Also support direct NLLB FLORES-200 codes such as "yue_Hant" or "ell_Grek".
    raw_clean = raw.strip()
    if _FLORES_RE.match(raw_clean):
        spec = BY_FLORES.get(raw_clean)
        if spec is not None:
            return spec.code, spec.flores
        return raw_clean, raw_clean
    return None


def language_display_name(code: str) -> str:
    """Human-readable label for a short or FLORES language code."""
    spec = BY_CODE.get(code) or BY_FLORES.get(code)
    return spec.name if spec is not None else code


def format_supported_languages(default_primary: str, default_secondary: str) -> str:
    """Render a compact Markdown list of supported language codes for `/langs`."""
    entries = [f"`{lang.code}` {lang.name}" for lang in LANGUAGES]
    return (
        f"**Default pair:** `{default_primary}` ↔ `{default_secondary}`\n"
        f"**Supported codes:** {', '.join(entries)}\n"
        "Any valid NLLB FLORES-200 code (e.g. `yue_Hant`, `ell_Grek`) is also accepted."
    )


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def normalize_chat_url(raw: str) -> str:
    """Validate and normalize CommonRoom server URL with trailing slash."""
    parsed = urlparse(raw.strip())
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError("CHAT_URL must be a plain http(s) URL with base path and no credentials/query.")
    path = parsed.path.rstrip("/") + "/"
    return f"{parsed.scheme}://{parsed.netloc}{path}"


@dataclass(frozen=True)
class BotConfig:
    """Validated runtime configuration for Translator Bot."""

    chat_url: str
    bot_issuer_token: str | None
    bot_token: str | None
    bot_conversations: tuple[str, ...] | None
    clear_stale_workers: bool
    worker_label: str
    worker_ttl_seconds: int
    worker_rotate_before_seconds: int
    state_path: Path
    model_dir: Path
    tokenizer_id: str
    device: str
    compute_type: str
    beam_size: int
    batch_window_ms: int
    max_batch_items: int
    max_batch_tokens: int
    max_chunk_tokens: int
    max_in_flight: int
    max_concurrent_sends: int
    max_writes_per_10s: int
    default_primary: str
    default_secondary: str
    ignore_bot_messages: bool
    show_language_tag: bool
    log_level: str

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "BotConfig":
        if env_file is not None:
            _load_dotenv(env_file)
        else:
            _load_dotenv(Path(".env"))

        raw_chat_url = (os.environ.get("CHAT_URL") or "").strip()
        if not raw_chat_url:
            raise ValueError("CHAT_URL must be configured (CommonRoom server URL including base path).")
        chat_url = normalize_chat_url(raw_chat_url)
        issuer = (os.environ.get("BOT_ISSUER_TOKEN") or "").strip() or None
        token = (os.environ.get("BOT_TOKEN") or "").strip() or None
        if not issuer and not token:
            raise ValueError("Either BOT_ISSUER_TOKEN or BOT_TOKEN must be configured.")

        raw_convs = (os.environ.get("BOT_CONVERSATIONS") or "").strip()
        conversations: tuple[str, ...] | None = None
        if raw_convs:
            conversations = tuple(c.strip() for c in raw_convs.split(",") if c.strip())

        worker_label = (os.environ.get("WORKER_LABEL") or "translator-worker").strip()
        if not (1 <= len(worker_label) <= 32):
            raise ValueError("WORKER_LABEL must be 1..32 characters.")

        worker_ttl = _env_int("WORKER_TTL_SECONDS", 86000, minimum=60, maximum=86400)
        rotate_before = _env_int(
            "WORKER_ROTATE_BEFORE_SECONDS",
            min(14400, max(30, worker_ttl // 6)),
            minimum=10,
            maximum=max(10, worker_ttl - 10),
        )

        device = (os.environ.get("DEVICE") or "auto").strip().lower()
        compute_type = (os.environ.get("COMPUTE_TYPE") or "auto").strip().lower()

        model_dir = Path(os.environ.get("MODEL_DIR") or "./models/nllb-200-distilled-600M-ct2")
        tokenizer_id = (os.environ.get("TOKENIZER_ID") or "").strip()
        if not tokenizer_id:
            if (model_dir / "tokenizer.json").is_file() or (model_dir / "sentencepiece.bpe.model").is_file():
                tokenizer_id = str(model_dir)
            else:
                tokenizer_id = "facebook/nllb-200-distilled-600M"

        primary_raw = os.environ.get("DEFAULT_PRIMARY", "en")
        secondary_raw = os.environ.get("DEFAULT_SECONDARY", "zh")
        primary = resolve_language(primary_raw)
        secondary = resolve_language(secondary_raw)
        if primary is None:
            raise ValueError(f"Unsupported DEFAULT_PRIMARY language: {primary_raw!r}")
        if secondary is None:
            raise ValueError(f"Unsupported DEFAULT_SECONDARY language: {secondary_raw!r}")
        if primary[0] == secondary[0]:
            raise ValueError("DEFAULT_PRIMARY and DEFAULT_SECONDARY must be different languages.")

        return cls(
            chat_url=chat_url,
            bot_issuer_token=issuer,
            bot_token=token,
            bot_conversations=conversations,
            clear_stale_workers=_env_bool("CLEAR_STALE_WORKERS", False),
            worker_label=worker_label,
            worker_ttl_seconds=worker_ttl,
            worker_rotate_before_seconds=rotate_before,
            state_path=Path(os.environ.get("BOT_STATE") or "./data/state.json"),
            model_dir=model_dir,
            tokenizer_id=tokenizer_id,
            device=device,
            compute_type=compute_type,
            beam_size=_env_int("BEAM_SIZE", 2, minimum=1, maximum=8),
            batch_window_ms=_env_int("BATCH_WINDOW_MS", 15, minimum=1, maximum=250),
            max_batch_items=_env_int("MAX_BATCH_ITEMS", 32, minimum=1, maximum=256),
            max_batch_tokens=_env_int("MAX_BATCH_TOKENS", 2048, minimum=256, maximum=16384),
            max_chunk_tokens=_env_int("MAX_CHUNK_TOKENS", 360, minimum=64, maximum=480),
            max_in_flight=_env_int("MAX_IN_FLIGHT", 32, minimum=1, maximum=128),
            max_concurrent_sends=_env_int("MAX_CONCURRENT_SENDS", 6, minimum=1, maximum=7),
            max_writes_per_10s=_env_int("MAX_WRITES_PER_10S", 24, minimum=1, maximum=29),
            default_primary=primary[0],
            default_secondary=secondary[0],
            ignore_bot_messages=_env_bool("IGNORE_BOT_MESSAGES", True),
            show_language_tag=_env_bool("SHOW_LANGUAGE_TAG", True),
            log_level=(os.environ.get("LOG_LEVEL") or "INFO").strip().upper(),
        )
