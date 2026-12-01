from __future__ import annotations

import argparse

from .codex_translation import CodexTranslationError
from .config import load_config
from .service import PdfCnTranslateService


def _parse_pages(value: str | None) -> list[int] | None:
    if not value:
        return None

    pages: list[int] = []
    for part in value.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            pages.extend(range(int(start) - 1, int(end)))
            continue
        pages.append(int(item) - 1)
    return pages or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Translate a PDF to Chinese.")
    parser.add_argument("source", help="Local PDF path or PDF URL")
    parser.add_argument(
        "--pages",
        help="1-based page list such as 1,3-5",
    )
    parser.add_argument(
        "--provider",
        choices=["codex", "openai", "litellm", "azure-openai"],
        help="Translation provider (defaults to API credentials when configured, otherwise Codex)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cpu", "cuda", "dml"],
        default="auto",
        help="ONNX Runtime execution backend",
    )
    parser.add_argument(
        "--thread",
        type=int,
        default=1,
        help="Translation worker thread count",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.provider)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    service = PdfCnTranslateService(
        config=config,
        backend=args.backend,
        thread_count=args.thread,
    )
    try:
        result = service.translate(args.source, pages=_parse_pages(args.pages))
    except CodexTranslationError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Source: {result.source_pdf}")
    print(f"Translated PDF: {result.translated_pdf}")
    print(f"Side-by-side PDF: {result.side_by_side_pdf}")
    return 0
