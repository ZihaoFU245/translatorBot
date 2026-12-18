"""CTranslate2 GPU micro-batched translation engine, masking, chunking, and language detection."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from translator_bot.config import BY_CODE, BY_LINGUA, LANGUAGES, BotConfig, resolve_language
from translator_bot.cuda_libs import ensure_cuda_libs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Syntax masking (code blocks, inline code, markdown media/links, URLs, @mentions)
# ---------------------------------------------------------------------------

_FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_OR_MEDIA_RE = re.compile(r"!?\[[^\]]*\]\((?:https?://[^)\s]+|/[^)\s]+)\)")
_RAW_URL_RE = re.compile(r"https?://[^\s<>]+")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._-])@[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

_EXISTING_BRACE_NUM_RE = re.compile(r"\{\s*(\d+)\s*\}")
_TRAILING_URL_PUNCT = ".,;:!?'\"])}>"


@dataclass(frozen=True)
class MaskedText:
    """Text with non-translatable inline spans replaced by collision-free {k} placeholders."""

    masked: str
    spans: dict[int, str]

    def has_translatable_content(self) -> bool:
        """True if anything besides fenced code, placeholders, whitespace, and punctuation remains."""
        without_fences = _FENCED_CODE_RE.sub(" ", self.masked)
        stripped = _EXISTING_BRACE_NUM_RE.sub(
            lambda m: "" if int(m.group(1)) in self.spans else m.group(0),
            without_fences,
        )
        return any(ch.isalnum() for ch in stripped)

    def text_for_detection(self) -> str:
        """Return prose only (without fenced code or placeholders) for language detection."""
        without_fences = _FENCED_CODE_RE.sub(" ", self.masked)
        cleaned = _EXISTING_BRACE_NUM_RE.sub(
            lambda m: " " if int(m.group(1)) in self.spans else m.group(0),
            without_fences,
        )
        return cleaned.strip()


def mask_text(text: str) -> MaskedText:
    """Replace inline code, links/media, URLs, and @mentions with collision-free {k} placeholders.

    Fenced code blocks (```...```) are left intact here so chunk_text emits them as
    literal pass-through segments that never enter the NMT model.
    """
    used_indices = {int(m.group(1)) for m in _EXISTING_BRACE_NUM_RE.finditer(text)}
    next_idx = 0
    spans: dict[int, str] = {}

    def _alloc(raw: str) -> str:
        nonlocal next_idx
        while next_idx in used_indices:
            next_idx += 1
        idx = next_idx
        used_indices.add(idx)
        next_idx += 1
        spans[idx] = raw
        return f"{{{idx}}}"

    def _stash(match: re.Match[str]) -> str:
        return _alloc(match.group(0))

    def _stash_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        suffix = ""
        while raw and raw[-1] in _TRAILING_URL_PUNCT:
            ch = raw[-1]
            if ch == ")" and raw.count("(") >= raw.count(")"):
                break
            if ch == "]" and raw.count("[") >= raw.count("]"):
                break
            suffix = ch + suffix
            raw = raw[:-1]
        if not raw:
            return match.group(0)
        return _alloc(raw) + suffix

    # Mask only non-fenced parts so fenced code blocks stay completely literal.
    parts = _FENCED_CODE_RE.split(text)
    out_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        if _FENCED_CODE_RE.fullmatch(part):
            out_parts.append(part)
            continue
        seg = _INLINE_CODE_RE.sub(_stash, part)
        seg = _MD_LINK_OR_MEDIA_RE.sub(_stash, seg)
        seg = _RAW_URL_RE.sub(_stash_url, seg)
        seg = _MENTION_RE.sub(_stash, seg)
        out_parts.append(seg)

    return MaskedText(masked="".join(out_parts), spans=spans)


def unmask_text(text: str, spans: dict[int, str]) -> str:
    """Restore stashed inline spans in translated text."""
    if not spans:
        return text

    def _restore(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx in spans:
            return spans[idx]
        return match.group(0)

    return _EXISTING_BRACE_NUM_RE.sub(_restore, text)


# ---------------------------------------------------------------------------
# Chunking (fenced-code pass-through, line-preserving, sentence-level for NLLB-200)
# ---------------------------------------------------------------------------

_LINE_SPLIT_RE = re.compile(r"(\n+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _default_token_counter(text: str) -> int:
    # Conservative fallback estimator when tokenizer is not provided (tests).
    return max(1, len(text) // 2)


@dataclass(frozen=True)
class ChunkedDocument:
    """Flattened translatable chunks with literal/newline reassembly layout."""

    chunks: tuple[str, ...]
    # Sequence of either ("chunk", index) or ("sep", literal_text)
    layout: tuple[tuple[str, int | str], ...]

    def reassemble(self, translated_chunks: list[str]) -> str:
        parts: list[str] = []
        for kind, val in self.layout:
            if kind == "chunk":
                assert isinstance(val, int)
                parts.append(translated_chunks[val])
            else:
                assert isinstance(val, str)
                parts.append(val)
        return "".join(parts)


def _hard_split_segment(
    segment: str,
    max_tokens: int,
    count_tokens,
) -> list[str]:
    """Split a single oversized segment on word or character boundaries."""
    if count_tokens(segment) <= max_tokens:
        return [segment]

    # Try splitting on spaces first.
    words = segment.split(" ")
    if len(words) > 1:
        pieces: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join((*current, word)) if current else word
            if current and count_tokens(candidate) > max_tokens:
                pieces.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            pieces.append(" ".join(current))
        final: list[str] = []
        for piece in pieces:
            if count_tokens(piece) <= max_tokens:
                final.append(piece)
            else:
                final.extend(_char_split(piece, max_tokens, count_tokens))
        return final

    return _char_split(segment, max_tokens, count_tokens)


def _char_split(text: str, max_tokens: int, count_tokens) -> list[str]:
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        lo = start + 1
        hi = n
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if count_tokens(text[start:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append(text[start:best])
        start = best
    return pieces


def chunk_text(
    text: str,
    max_chunk_tokens: int = 360,
    count_tokens=_default_token_counter,
) -> ChunkedDocument:
    """Split text into sentence-level chunks while preserving fenced code blocks and line breaks.

    NLLB-200 is a sentence-level NMT model: translating individual sentences in a single
    GPU batch avoids multi-sentence truncation and improves both quality and parallelism.
    """
    chunks: list[str] = []
    layout: list[tuple[str, int | str]] = []

    for block in _FENCED_CODE_RE.split(text):
        if not block:
            continue
        if _FENCED_CODE_RE.fullmatch(block):
            layout.append(("sep", block))
            continue

        for part in _LINE_SPLIT_RE.split(block):
            if not part:
                continue
            if _LINE_SPLIT_RE.fullmatch(part):
                layout.append(("sep", part))
                continue

            # Preserve leading/trailing spaces on the line if any.
            stripped = part.strip()
            if not stripped:
                layout.append(("sep", part))
                continue

            raw_sentences = [s for s in _SENTENCE_SPLIT_RE.split(stripped) if s]
            sentences: list[str] = []
            for sent in raw_sentences:
                sentences.extend(_hard_split_segment(sent, max_chunk_tokens, count_tokens))

            for i, sent in enumerate(sentences):
                if i > 0:
                    layout.append(("sep", " "))
                layout.append(("chunk", len(chunks)))
                chunks.append(sent)

    return ChunkedDocument(chunks=tuple(chunks), layout=tuple(layout))


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

def _script_heuristic(text: str) -> str | None:
    """Fast script heuristic for short CJK/Kana/Hangul/Cyrillic/Arabic/Hebrew/Thai/Devanagari texts."""
    if not text:
        return None
    kana = 0
    hangul = 0
    han = 0
    cyrillic = 0
    arabic = 0
    hebrew = 0
    thai = 0
    devanagari = 0
    latin = 0

    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
            kana += 1
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            hangul += 1
        elif 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            han += 1
        elif 0x0400 <= cp <= 0x04FF:
            cyrillic += 1
        elif 0x0600 <= cp <= 0x06FF:
            arabic += 1
        elif 0x0590 <= cp <= 0x05FF:
            hebrew += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            thai += 1
        elif 0x0900 <= cp <= 0x097F:
            devanagari += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1

    total = kana + hangul + han + cyrillic + arabic + hebrew + thai + devanagari + latin
    if total == 0:
        return None
    if kana >= 1 and (kana + han) >= latin:
        return "ja"
    if hangul >= 1 and hangul >= latin:
        return "ko"
    if han >= 1 and han >= latin and kana == 0 and hangul == 0:
        return "zh"
    if thai >= 2 and thai >= latin:
        return "th"
    if hebrew >= 2 and hebrew >= latin:
        return "he"
    if devanagari >= 2 and devanagari >= latin:
        return "hi"
    return None


class LanguageDetector:
    """Lingua-backed language detector restricted to configured bot languages."""

    def __init__(self, fallback_code: str = "en") -> None:
        self._fallback = fallback_code
        self._detector = None
        self._lock = threading.Lock()

    def _ensure_detector(self):
        if self._detector is not None:
            return self._detector
        with self._lock:
            if self._detector is not None:
                return self._detector
            from lingua import Language, LanguageDetectorBuilder

            lingua_langs = [
                getattr(Language, spec.lingua)
                for spec in LANGUAGES
                if spec.lingua is not None and hasattr(Language, spec.lingua)
            ]
            self._detector = LanguageDetectorBuilder.from_languages(*lingua_langs).build()
            return self._detector

    def detect(self, text: str) -> tuple[str, float]:
        """Return (short_code, confidence in [0.0, 1.0])."""
        clean = text.strip()
        if not clean:
            return self._fallback, 0.0

        heuristic = _script_heuristic(clean)
        if heuristic is not None and len(clean) <= 16:
            return heuristic, 0.99

        detector = self._ensure_detector()
        confidences = detector.compute_language_confidence_values(clean)
        if confidences:
            top = confidences[0]
            spec = BY_LINGUA.get(top.language.name)
            if spec is not None:
                # Prefer script heuristic when Lingua is uncertain on CJK/Kana/Hangul.
                if heuristic is not None and top.value < 0.75:
                    return heuristic, 0.95
                return spec.code, float(top.value)

        if heuristic is not None:
            return heuristic, 0.9
        return self._fallback, 0.0


# ---------------------------------------------------------------------------
# Translation Backend protocol & CTranslate2 CUDA implementation
# ---------------------------------------------------------------------------

class TranslationBackend(Protocol):
    """Low-level synchronous batch translation backend owned by the GPU worker thread."""

    @property
    def device_label(self) -> str: ...

    @property
    def model_label(self) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def translate_batch(
        self,
        items: list[tuple[str, str, str]],
    ) -> list[str]:
        """Translate a batch of (text, src_flores, tgt_flores) tuples."""
        ...

    def close(self) -> None: ...


def select_compute_type(
    device: str,
    requested: str,
    supported: set[str],
    *,
    is_apple_silicon: bool = False,
) -> str:
    """Negotiate the best supported CTranslate2 compute type for the active hardware."""
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "default") and req in supported:
        return req

    if device == "cuda":
        preference = ("int8_float16", "float16", "int8", "bfloat16", "float32")
    elif is_apple_silicon:
        # CTranslate2 on macOS ARM64 links Apple Accelerate (AMX/NEON) for CPU matmuls.
        preference = ("int8", "float16", "float32")
    else:
        preference = ("int8", "int8_float32", "float32")

    for candidate in preference:
        if candidate in supported:
            if req not in ("auto", "default"):
                logger.warning(
                    "Requested compute_type=%r is not supported on %s (supported=%s); using %r.",
                    req,
                    device,
                    sorted(supported),
                    candidate,
                )
            return candidate
    return "default"


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


class CTranslate2Backend:
    """CTranslate2 + NLLB-200 backend for NVIDIA CUDA GPUs, Apple Silicon (Accelerate), and CPUs."""

    def __init__(
        self,
        model_dir: Path,
        tokenizer_id: str,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 2,
        max_batch_tokens: int = 2048,
    ) -> None:
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Converted CTranslate2 model directory not found: {model_dir}. "
                "Run `uv run bot convert` first."
            )

        ensure_cuda_libs()
        import ctranslate2
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()

        try:
            cuda_count = ctranslate2.get_cuda_device_count()
        except Exception:
            cuda_count = 0

        resolved_device = (device or "auto").strip().lower()
        if resolved_device == "auto":
            resolved_device = "cuda" if cuda_count > 0 else "cpu"
        elif resolved_device == "cuda" and cuda_count == 0:
            logger.warning("CUDA requested but no CUDA device detected; falling back to CPU.")
            resolved_device = "cpu"

        apple_silicon = resolved_device == "cpu" and _is_apple_silicon()
        try:
            supported = set(ctranslate2.get_supported_compute_types(resolved_device))
        except Exception:
            supported = set()
        resolved_compute = select_compute_type(
            resolved_device,
            compute_type,
            supported,
            is_apple_silicon=apple_silicon,
        )

        self._device = resolved_device
        self._apple_silicon = apple_silicon
        self._compute_type = resolved_compute
        self._beam_size = beam_size
        self._max_batch_tokens = max_batch_tokens
        self._model_label = model_dir.name
        self._tok_lock = threading.Lock()
        cpu_threads = min(max(os.cpu_count() or 4, 2), 8)

        logger.info(
            "Loading CTranslate2 model=%s device=%s compute_type=%s beam_size=%d",
            self._model_label,
            self.device_label,
            self._compute_type,
            self._beam_size,
        )
        self._translator = ctranslate2.Translator(
            str(model_dir),
            device=self._device,
            compute_type=self._compute_type,
            inter_threads=1,
            intra_threads=0 if self._device == "cuda" else cpu_threads,
        )
        local_only = Path(tokenizer_id).is_dir()
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id,
            local_files_only=local_only,
        )
        self._eos_token = self._tokenizer.eos_token or "</s>"

    @property
    def device_label(self) -> str:
        dev = "cpu-accelerate" if self._apple_silicon else self._device
        return f"{dev} ({self._compute_type})"

    @property
    def model_label(self) -> str:
        return self._model_label

    def count_tokens(self, text: str) -> int:
        with self._tok_lock:
            return len(self._tokenizer.encode(text, add_special_tokens=False))

    def _encode_source(self, text: str, src_flores: str) -> list[str]:
        # NLLB-200 expects [src_lang_token, ...subword_pieces..., "</s>"].
        # Encoding with add_special_tokens=False avoids mutating tokenizer.src_lang across threads.
        with self._tok_lock:
            ids = self._tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=510,
            )
            subwords = self._tokenizer.convert_ids_to_tokens(ids)
        return [src_flores, *subwords, self._eos_token]

    def _decode_target(self, tokens: list[str], tgt_flores: str) -> str:
        if tokens and tokens[0] == tgt_flores:
            tokens = tokens[1:]
        with self._tok_lock:
            ids = self._tokenizer.convert_tokens_to_ids(tokens)
            return self._tokenizer.decode(ids, skip_special_tokens=True).strip()

    def translate_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        if not items:
            return []
        sources = [self._encode_source(text, src_flores) for text, src_flores, _ in items]
        target_prefixes = [[tgt_flores] for _, _, tgt_flores in items]

        results = self._translator.translate_batch(
            sources,
            target_prefix=target_prefixes,
            beam_size=self._beam_size,
            max_decoding_length=512,
            max_batch_size=self._max_batch_tokens,
            batch_type="tokens",
            return_scores=False,
        )
        return [
            self._decode_target(res.hypotheses[0], items[i][2])
            for i, res in enumerate(results)
        ]

    def close(self) -> None:
        # Release translator resources cleanly.
        self._translator = None


# ---------------------------------------------------------------------------
# Async GPU Micro-Batcher
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TranslationResult:
    """Structured translation output."""

    text: str
    source_lang: str
    target_lang: str
    confidence: float
    latency_ms: float
    chunks: int
    skipped_same_language: bool = False


@dataclass
class EngineStats:
    """Lightweight operational telemetry for `/status`."""

    total_requests: int = 0
    total_chunks: int = 0
    total_batches: int = 0
    max_batch_seen: int = 0
    total_batch_ms: float = 0.0
    started_at: float = field(default_factory=time.monotonic)

    @property
    def avg_batch_ms(self) -> float:
        return self.total_batch_ms / self.total_batches if self.total_batches else 0.0

    @property
    def avg_chunks_per_batch(self) -> float:
        return self.total_chunks / self.total_batches if self.total_batches else 0.0


@dataclass
class _BatchRequest:
    chunks: tuple[str, ...]
    src_flores: str
    tgt_flores: str
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[list[str]]


class TranslationEngine:
    """Single-worker-thread GPU micro-batcher exposing an async translation API."""

    def __init__(
        self,
        backend: TranslationBackend,
        *,
        detector: LanguageDetector | None = None,
        default_primary: str = "en",
        default_secondary: str = "zh",
        batch_window_ms: int = 15,
        max_batch_items: int = 32,
        max_chunk_tokens: int = 360,
    ) -> None:
        self._backend = backend
        self._detector = detector or LanguageDetector(fallback_code=default_primary)
        self.default_primary = default_primary
        self.default_secondary = default_secondary
        self._batch_window_s = batch_window_ms / 1000.0
        self._max_batch_items = max_batch_items
        self._max_chunk_tokens = max_chunk_tokens

        self._queue: queue.Queue[_BatchRequest | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = False
        self.stats = EngineStats()

    @classmethod
    def from_config(cls, config: BotConfig) -> "TranslationEngine":
        backend = CTranslate2Backend(
            config.model_dir,
            config.tokenizer_id,
            device=config.device,
            compute_type=config.compute_type,
            beam_size=config.beam_size,
            max_batch_tokens=config.max_batch_tokens,
        )
        return cls(
            backend,
            detector=LanguageDetector(fallback_code=config.default_primary),
            default_primary=config.default_primary,
            default_secondary=config.default_secondary,
            batch_window_ms=config.batch_window_ms,
            max_batch_items=config.max_batch_items,
            max_chunk_tokens=config.max_chunk_tokens,
        )

    @property
    def device_label(self) -> str:
        return self._backend.device_label

    @property
    def model_label(self) -> str:
        return self._backend.model_label

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._closed = False
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="translator-gpu-worker",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        self._backend.close()

    def detect_language(self, text: str) -> tuple[str, float]:
        masked = mask_text(text)
        clean = masked.text_for_detection()
        return self._detector.detect(clean)

    def _choose_target(self, src_code: str, explicit_target: str | None) -> tuple[str, str]:
        if explicit_target is not None:
            resolved = resolve_language(explicit_target)
            if resolved is None:
                raise ValueError(f"Unsupported target language: {explicit_target!r}")
            return resolved

        # Auto-pair routing: secondary <-> primary (treat zh-tw as secondary when secondary is zh).
        src_is_secondary = src_code == self.default_secondary or (
            self.default_secondary == "zh" and src_code == "zh-tw"
        )
        target_code = self.default_primary if src_is_secondary else self.default_secondary
        spec = BY_CODE[target_code]
        return spec.code, spec.flores

    async def translate(
        self,
        text: str,
        *,
        target_lang: str | None = None,
        source_lang: str | None = None,
    ) -> TranslationResult:
        """Mask, detect, chunk, micro-batch on GPU, restore, and return TranslationResult."""
        if self._closed:
            raise RuntimeError("TranslationEngine is closed.")
        if self._thread is None or not self._thread.is_alive():
            self.start()

        t0 = time.perf_counter()
        masked = mask_text(text)

        if source_lang is not None:
            src_resolved = resolve_language(source_lang)
            if src_resolved is None:
                raise ValueError(f"Unsupported source language: {source_lang!r}")
            src_code, src_flores = src_resolved
            confidence = 1.0
        else:
            src_code, confidence = self._detector.detect(masked.text_for_detection())
            src_resolved = resolve_language(src_code)
            src_flores = src_resolved[1] if src_resolved else BY_CODE[self.default_primary].flores

        tgt_code, tgt_flores = self._choose_target(src_code, target_lang)

        if not masked.has_translatable_content():
            return TranslationResult(
                text=text,
                source_lang=src_code,
                target_lang=tgt_code,
                confidence=confidence,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                chunks=0,
                skipped_same_language=False,
            )

        if src_flores == tgt_flores:
            return TranslationResult(
                text=text,
                source_lang=src_code,
                target_lang=tgt_code,
                confidence=confidence,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                chunks=0,
                skipped_same_language=True,
            )

        doc = chunk_text(
            masked.masked,
            max_chunk_tokens=self._max_chunk_tokens,
            count_tokens=self._backend.count_tokens,
        )
        if not doc.chunks:
            return TranslationResult(
                text=text,
                source_lang=src_code,
                target_lang=tgt_code,
                confidence=confidence,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                chunks=0,
            )

        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[str]] = loop.create_future()
        self._queue.put(
            _BatchRequest(
                chunks=doc.chunks,
                src_flores=src_flores,
                tgt_flores=tgt_flores,
                loop=loop,
                future=future,
            )
        )
        translated_chunks = await future
        rejoined = doc.reassemble(translated_chunks)
        restored = unmask_text(rejoined, masked.spans)

        self.stats.total_requests += 1
        return TranslationResult(
            text=restored,
            source_lang=src_code,
            target_lang=tgt_code,
            confidence=confidence,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            chunks=len(doc.chunks),
        )

    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return

            batch: list[_BatchRequest] = [first]
            total_chunks = len(first.chunks)
            deadline = time.monotonic() + self._batch_window_s
            stop_after = False

            while total_chunks < self._max_batch_items:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    stop_after = True
                    break
                batch.append(nxt)
                total_chunks += len(nxt.chunks)

            flat_items: list[tuple[str, str, str]] = []
            for req in batch:
                for ch in req.chunks:
                    flat_items.append((ch, req.src_flores, req.tgt_flores))

            t0 = time.perf_counter()
            try:
                outputs = self._backend.translate_batch(flat_items)
            except Exception as exc:
                for req in batch:
                    if not req.future.done():
                        req.loop.call_soon_threadsafe(req.future.set_exception, exc)
            else:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.stats.total_batches += 1
                self.stats.total_chunks += len(flat_items)
                self.stats.total_batch_ms += elapsed_ms
                if len(flat_items) > self.stats.max_batch_seen:
                    self.stats.max_batch_seen = len(flat_items)

                offset = 0
                for req in batch:
                    count = len(req.chunks)
                    req_out = outputs[offset : offset + count]
                    offset += count
                    if not req.future.done():
                        req.loop.call_soon_threadsafe(req.future.set_result, req_out)

            if stop_after:
                return
