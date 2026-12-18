# translatorBot

A fast, resource-efficient Python external worker for **CommonRoom** (Bot API v2) powered by **CTranslate2 + NLLB-200** with a parallel micro-batching engine for **NVIDIA CUDA GPUs**, **Apple Silicon (Apple Accelerate)**, and **multi-core CPUs**.

## Features

- **Reply or quote with `@translator`**:
  - **Whole-message reply:** click **Reply** on any message and send `@translator` (auto `en` ↔ `zh`), `@translator ja`, or `@translator /to ja`. Fetches the full untruncated message (even beyond CommonRoom's 160-character reply preview cap) via local tail cache or `GET /api/history?message_id=...`.
  - **Selective quote:** highlight any passage in the CommonRoom web UI, quote it, and add `@translator` (with optional language code). Automatically unescapes CommonRoom's literal Markdown quoting.
  - **Inline text:** `@translator /to ja Hello world` or `@translator Hello world`.
- **Native browser autocomplete**: advertises `/to` (with featured language subcommands), `/langs`, `/detect`, `/status`, and `/help` via Bot API v2 `commands_ready` / `commands_response`.
- **Parallel micro-batching & cross-platform acceleration**:
  - A single dedicated worker thread coalesces concurrent requests (`15 ms` window, up to `32` chunks / `2048` tokens) into one `ctranslate2.Translator.translate_batch(...)` call.
  - **NVIDIA CUDA GPUs:** automatically negotiates the best supported precision (`int8_float16` on Tensor Core GPUs, falling back to `int8`/`float32` on older cards) in ~0.7–1.0 GB VRAM with no PyTorch loaded at runtime.
  - **macOS (Apple Silicon):** uses CTranslate2's native **Apple Accelerate (AMX/NEON)** backend automatically on `DEVICE=auto`.
  - **CPU-only Linux / Windows:** runs quantized `int8` inference with multi-threaded BLAS and zero CUDA download overhead.
- **Syntax preservation**: keeps fenced code blocks completely literal and masks inline code, Markdown links/media paths (`/api/media/...`), raw URLs, and `@mentions` before translation.
- **Bot API v2 reliability**:
  - `Bot-Api-Version: 2` on every HTTP request and WebSocket upgrade.
  - Issuer-token-only operation: mints 24-hour worker tokens via `POST /api/bot/credentials`, rotates them atomically with `replace` before expiry, recovers cleanly on `401`, and revokes on graceful shutdown.
  - WebSocket `/ws?delta=1` + `?resume=...` delta synchronization with revision-mismatch resync and exponential backoff.
  - Worker-local durable checkpoints (`0600`, atomic `os.replace`) with sliding-window concurrency watermarks; never calls `/api/read`.
  - Deterministic `Idempotency-Key`s, automatic `[i/n]` splitting over 4,000 Unicode chars, bounded outbound concurrency (`<= 6`), rate limiting (`<= 24` writes / `10s`), and transient `working`/`idle` activity indicators.

## Requirements

- `uv` (manages Python 3.14 automatically from `.python-version`).
- A CommonRoom server speaking **Bot API v2**.
- Optional: NVIDIA GPU with CUDA 12+ driver (install with `--extra cuda`).

## Quick Start

```bash
# 1. Install runtime dependencies:
#    - With an NVIDIA GPU (Linux / Windows):
uv sync --extra cuda
#    - On macOS (Apple Silicon Accelerate / Intel) or CPU-only Linux / Windows:
uv sync

# 2. One-time model conversion to CTranslate2 format (~618 MB on disk, ~1 GB VRAM)
uv run --extra convert bot convert

# 3. Provision the bot on your CommonRoom server (stdin console or global admin):
#      /bot new translator #your-room
#      /bot token new translator issuer

# 4. Configure environment
cp .env.example .env
chmod 600 .env
# Edit .env and set CHAT_URL and BOT_ISSUER_TOKEN

# 5. Start the bot
uv run bot
```

> If connecting directly to `chatd` over loopback/LAN HTTP in production without an HTTPS reverse proxy, enable `"direct_bot_http": true` in CommonRoom's `config.json`.

## Chat Usage & Commands

| Usage | Behavior |
| --- | --- |
| Reply with `@translator` | Auto-detect source language and translate (`en` ↔ `zh` by default) |
| Reply with `@translator ja` or `@translator /to ja` | Translate the full replied-to message to Japanese |
| Quote passage + `@translator [lang]` | Translate only the quoted excerpt |
| `@translator /to <lang> <text>` | Translate inline text to `<lang>` |
| `@translator <text>` | Translate inline text using the default pair |
| `@translator /langs` | List supported short language codes and default pair |
| `@translator /detect [text]` | Detect language of replied/quoted or inline text |
| `@translator /status` | Show model, device, batch stats, and uptime |
| `@translator /help` | Show concise usage guide |

24 short codes (`en`, `zh`, `zh-tw`, `ja`, `ko`, `es`, `fr`, `de`, `ru`, `pt`, `it`, `ar`, `hi`, `vi`, `th`, `id`, `nl`, `pl`, `tr`, `uk`, `sv`, `cs`, `he`, `fa`) plus any NLLB FLORES-200 code (e.g. `yue_Hant`, `ell_Grek`) are supported.

## Configuration

All settings can be set via environment variables or `.env` (see [.env.example](.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `CHAT_URL` | *(required)* | CommonRoom server URL including base path |
| `BOT_ISSUER_TOKEN` | — | Preferred: issuer token for automatic 24h worker minting & rotation |
| `BOT_TOKEN` | — | Alternative (dev only): static worker token |
| `CLEAR_STALE_WORKERS` | `false` (`true` in `.env.example`) | Clear orphaned worker tokens on startup (recommended for single-instance runs) |
| `BOT_STATE` | `./data/state.json` | Durable checkpoint path (created `0600`) |
| `MODEL_DIR` | `./models/nllb-200-distilled-600M-ct2` | Converted CTranslate2 model directory |
| `DEVICE` | `auto` | `auto` (CUDA if present, else CPU/Accelerate), `cuda`, or `cpu` |
| `COMPUTE_TYPE` | `auto` | Auto-negotiated per device (`int8_float16`, `float16`, `int8`, `float32`) |
| `BEAM_SIZE` | `2` | Beam search width (`1`–`8`) |
| `BATCH_WINDOW_MS` | `15` | Micro-batch coalescing window in milliseconds |
| `DEFAULT_PRIMARY` / `DEFAULT_SECONDARY` | `en` / `zh` | Default bidirectional pair for bare `@translator` |

### Upgrading the Translation Model

Swap to a larger NLLB-200 checkpoint with zero code changes:

```bash
uv run --extra convert bot convert \
  --model facebook/nllb-200-distilled-1.3B \
  --output ./models/nllb-200-distilled-1.3B-ct2 \
  --quantization int8_float16
```

Then point `MODEL_DIR` in `.env` to the new directory and restart.

## Production `systemd` Deployment

```bash
# 1. Create dedicated unprivileged user and private state directory
sudo useradd --system --no-create-home --shell /usr/sbin/nologin translator-bot
sudo install -d -o translator-bot -g translator-bot -m 0700 /var/lib/commonroom-translator

# 2. Deploy translatorBot (with .venv/ and models/) to /opt/translatorBot
#    and write /etc/commonroom-translator.env (chmod 600):
#      CHAT_URL=<your-commonroom-server-url>
#      BOT_ISSUER_TOKEN=<your-issuer-token>
#      CLEAR_STALE_WORKERS=true
#      BOT_STATE=/var/lib/commonroom-translator/state.json
#      MODEL_DIR=/opt/translatorBot/models/nllb-200-distilled-600M-ct2

# 3. Install and enable the service
sudo cp deploy/translator-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now translator-bot
sudo journalctl -u translator-bot -f
```

## Testing & Benchmarking

```bash
# Unit tests (no GPU or server required)
uv run pytest tests/test_parser.py tests/test_masking.py tests/test_engine.py -v

# Parallel micro-batch benchmark (32 concurrent mixed requests)
uv run bot benchmark --concurrency 32

# Full end-to-end integration test against a live CommonRoom chatd server
CHATD_BIN=/path/to/chatd uv run pytest tests/test_live_server.py -v
```

## License

Licensed under the [GNU General Public License v3.0 or later](LICENSE).
