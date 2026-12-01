from __future__ import annotations

from pathlib import Path

from .codex_translation import CodexTranslator
from .config import SkillConfig
from .io import ensure_local_pdf
from .models import TranslationResult
from .vendor.pdf2zh_core.doclayout import OnnxModel, set_backend
from .vendor.pdf2zh_core.high_level import translate_stream


class PdfCnTranslateService:
    def __init__(
        self, config: SkillConfig, backend: str = "auto", thread_count: int = 1
    ) -> None:
        self.config = config
        self.backend = backend
        self.thread_count = max(1, thread_count)
        self._model: OnnxModel | None = None

    def translate(self, source: str, pages: list[int] | None = None) -> TranslationResult:
        source_pdf, source_label = ensure_local_pdf(source)
        translation_options = {}
        if self.config.provider == "codex":
            translation_options["batch_translate"] = CodexTranslator().translate_batch
        output_dir = self.config.output_root / source_label
        output_dir.mkdir(parents=True, exist_ok=True)

        translated_pdf = output_dir / "translated_zh_cn.pdf"
        side_by_side_pdf = output_dir / "side_by_side_zh_cn.pdf"
        stale_interleaved_pdf = output_dir / "interleaved_zh_cn.pdf"
        if stale_interleaved_pdf.exists():
            stale_interleaved_pdf.unlink()

        source_bytes = source_pdf.read_bytes()
        translated_bytes, dual_bytes = translate_stream(
            source_bytes,
            pages=pages,
            lang_in="en",
            lang_out="zh",
            service=self._service_name(),
            thread=self.thread_count,
            dual_layout="side-by-side",
            model=self._load_model(),
            envs=self.config.translator_envs(),
            **translation_options,
        )
        translated_pdf.write_bytes(translated_bytes)
        side_by_side_pdf.write_bytes(dual_bytes)

        return TranslationResult(
            source_label=source_label,
            source_pdf=source_pdf,
            output_dir=output_dir,
            translated_pdf=translated_pdf,
            side_by_side_pdf=side_by_side_pdf,
        )

    def _load_model(self) -> OnnxModel:
        if self._model is None:
            set_backend(self.backend)
            self._model = OnnxModel.load_available()
        return self._model

    def _service_name(self) -> str:
        if self.config.provider in {"azure-openai", "codex"}:
            return self.config.provider
        return "openai"
