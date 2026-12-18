"""CLI entrypoint, signal handling, model conversion helper, and GPU benchmark."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from translator_bot.bot_client import TranslatorBotClient
from translator_bot.config import BotConfig
from translator_bot.engine import CTranslate2Backend, TranslationEngine


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Keep third-party HTTP/WS loggers quiet so URLs or headers are never noisy.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


async def _run_bot(env_file: Path | None) -> int:
    config = BotConfig.from_env(env_file=env_file)
    _configure_logging(config.log_level)

    engine = TranslationEngine.from_config(config)
    client = TranslatorBotClient(config, engine)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop(sig_name: str) -> None:
        if not stop_event.is_set():
            logging.getLogger(__name__).info("Received %s; shutting down gracefully...", sig_name)
            stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig.name)
        except NotImplementedError:
            pass

    await client.run(stop_event=stop_event)
    return 0


def _run_convert(args: argparse.Namespace) -> int:
    converter = shutil.which("ct2-transformers-converter")
    if converter is None:
        print("Error: ct2-transformers-converter not found in PATH.", file=sys.stderr)
        return 1
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "Model conversion requires PyTorch. Run:\n"
            "  uv run --extra convert bot convert",
            file=sys.stderr,
        )
        return 1

    output_dir = Path(args.output)
    cmd = [
        converter,
        "--model",
        args.model,
        "--output_dir",
        str(output_dir),
        "--quantization",
        args.quantization,
        "--copy_files",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
    ]
    if args.force:
        cmd.append("--force")

    print(f"Converting {args.model} -> {output_dir} ({args.quantization})...")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode
    print(f"Conversion complete: {output_dir}")
    return 0


async def _run_benchmark(args: argparse.Namespace) -> int:
    _configure_logging("INFO")
    model_dir = Path(args.model_dir)
    tokenizer_id = (
        str(model_dir)
        if (model_dir / "tokenizer.json").is_file()
        else "facebook/nllb-200-distilled-600M"
    )
    backend = CTranslate2Backend(
        model_dir,
        tokenizer_id,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        max_batch_tokens=args.max_batch_tokens,
    )
    engine = TranslationEngine(
        backend,
        batch_window_ms=args.batch_window_ms,
        max_batch_items=args.max_batch_items,
    )
    engine.start()

    samples = [
        ("Hello team, the deployment completed cleanly with zero errors.", "zh"),
        ("我们今晚八点开会讨论新版本的发布计划和性能测试结果。", "en"),
        ("Please review `server/src/bots/socket.rs` and check `/docs/bots.md` before merging @alice.", "ja"),
        (
            "CommonRoom uses a single Rust server binary with SQLite WAL or PostgreSQL storage. "
            "External bots communicate over Bot API v2 using scoped 24-hour worker tokens, "
            "WebSocket delta frames for real-time updates, and deterministic idempotency keys "
            "for reliable delivery across transient network failures and restarts. "
            "Parallel translation requests are micro-batched for high throughput "
            "and low latency while preserving Markdown code blocks, links, and mentions intact.",
            "zh",
        ),
    ]

    try:
        # Warm-up pass
        await engine.translate("Warmup sentence for CUDA kernel initialization.", target_lang="zh")

        tasks = []
        t0 = time.perf_counter()
        for i in range(args.concurrency):
            text, tgt = samples[i % len(samples)]
            tasks.append(engine.translate(text, target_lang=tgt))
        results = await asyncio.gather(*tasks)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        latencies = sorted(r.latency_ms for r in results)
        p50 = statistics.median(latencies)
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        st = engine.stats
        print(f"Device: {engine.device_label} | Model: {engine.model_label}")
        print(f"Concurrency: {args.concurrency} requests")
        print(f"Wall time: {wall_ms:.1f} ms ({args.concurrency / (wall_ms / 1000.0):.1f} req/s)")
        print(f"Latency: p50={p50:.1f} ms, p95={p95:.1f} ms, max={latencies[-1]:.1f} ms")
        print(
            f"Batches: {st.total_batches} total, max_batch={st.max_batch_seen}, "
            f"avg_chunks/batch={st.avg_chunks_per_batch:.1f}, avg_batch_ms={st.avg_batch_ms:.1f} ms"
        )
        print("\nSample outputs:")
        for idx in range(min(len(samples), len(results))):
            r = results[idx]
            print(f"  [{r.source_lang} -> {r.target_lang}] {r.text}")
    finally:
        engine.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bot",
        description="CommonRoom Bot API v2 parallel GPU translator bot",
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run the CommonRoom translator bot (default)")
    run_p.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")

    conv_p = sub.add_parser("convert", help="Convert a HuggingFace NLLB-200 model to CTranslate2")
    conv_p.add_argument(
        "--model",
        default="facebook/nllb-200-distilled-600M",
        help="HuggingFace model ID (default: facebook/nllb-200-distilled-600M)",
    )
    conv_p.add_argument(
        "--output",
        default="./models/nllb-200-distilled-600M-ct2",
        help="Output directory for converted CTranslate2 model",
    )
    conv_p.add_argument(
        "--quantization",
        default="int8_float16",
        choices=("int8_float16", "float16", "int8", "float32"),
        help="CTranslate2 quantization type (default: int8_float16)",
    )
    conv_p.add_argument("--force", action="store_true", help="Overwrite existing output directory")

    bench_p = sub.add_parser("benchmark", help="Benchmark concurrent micro-batched translation")
    bench_p.add_argument("--model-dir", default="./models/nllb-200-distilled-600M-ct2")
    bench_p.add_argument("--concurrency", type=int, default=32)
    bench_p.add_argument("--device", default="auto")
    bench_p.add_argument("--compute-type", default="auto")
    bench_p.add_argument("--beam-size", type=int, default=2)
    bench_p.add_argument("--batch-window-ms", type=int, default=15)
    bench_p.add_argument("--max-batch-items", type=int, default=32)
    bench_p.add_argument("--max-batch-tokens", type=int, default=2048)

    return parser


def cli(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "convert":
        raise SystemExit(_run_convert(args))
    if cmd == "benchmark":
        raise SystemExit(asyncio.run(_run_benchmark(args)))
    env_file = getattr(args, "env_file", None)
    raise SystemExit(asyncio.run(_run_bot(env_file)))


if __name__ == "__main__":
    cli()
