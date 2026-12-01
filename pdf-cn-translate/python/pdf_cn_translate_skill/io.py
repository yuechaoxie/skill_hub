from __future__ import annotations

import re
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def sanitize_stem(name: str) -> str:
    stem = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)
    stem = unquote(stem).strip()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return stem or "document"


def resolve_source_label(source: str) -> str:
    if is_url(source):
        parsed = urlparse(source)
        return sanitize_stem(Path(parsed.path).name or "document")
    return sanitize_stem(Path(source).name)


def ensure_local_pdf(source: str) -> tuple[Path, str]:
    if is_url(source):
        response = requests.get(source, timeout=60)
        response.raise_for_status()
        suffix = ".pdf"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(response.content)
            local_path = Path(handle.name)
        return local_path, resolve_source_label(source)

    pdf_path = Path(source).expanduser().resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF input is supported: {pdf_path}")
    return pdf_path, resolve_source_label(source)
