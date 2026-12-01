from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TranslationResult:
    source_label: str
    source_pdf: Path
    output_dir: Path
    translated_pdf: Path
    side_by_side_pdf: Path
