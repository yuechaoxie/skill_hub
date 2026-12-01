from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pdf_cn_translate_skill.cli import _parse_pages, build_parser
from pdf_cn_translate_skill.codex_translation import CodexTranslationError, CodexTranslator
from pdf_cn_translate_skill.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_ROOT,
    SkillConfig,
    load_config,
)
from pdf_cn_translate_skill.io import is_url, resolve_source_label, sanitize_stem
from pdf_cn_translate_skill.models import TranslationResult
from pdf_cn_translate_skill.service import PdfCnTranslateService
from pdf_cn_translate_skill.vendor.pdf2zh_core.translator import BaseTranslator, OpenAITranslator
from pdf_cn_translate_skill.vendor.pdf2zh_core.high_level import (
    build_dual_document,
    validate_dual_layout,
)
from pymupdf import Document


@pytest.fixture(autouse=True)
def _isolate_skill_local_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(
        "pdf_cn_translate_skill.config.LOCAL_ENV_FILE",
        tmp_path / "missing-skill.env",
    )


def _make_doc(width: float, height: float, text: str) -> Document:
    doc = Document()
    page = doc.new_page(width=width, height=height)
    page.insert_text((36, 72), text)
    return doc


def test_load_config_prefers_pdf_translate_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_TRANSLATE_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PDF_TRANSLATE_API_KEY", "sk-test")
    monkeypatch.setenv("PDF_TRANSLATE_MODEL", "gpt-5.4-mini")

    config = load_config()

    assert config.base_url == "https://example.invalid/v1"
    assert config.api_key == "sk-test"
    assert config.model == "gpt-5.4-mini"


def test_load_config_reads_skill_local_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            (
                "PDF_TRANSLATE_BASE_URL=https://llm-gateway.carizon.work/v1",
                "PDF_TRANSLATE_API_KEY=sk-local",
                "PDF_TRANSLATE_MODEL=deepseek-v4-pro-direct",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("PDF_TRANSLATE_BASE_URL", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_API_KEY", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setattr("pdf_cn_translate_skill.config.LOCAL_ENV_FILE", env_file)
    monkeypatch.setattr(
        "pdf_cn_translate_skill.config.DEFAULT_CODEX_CONFIG",
        tmp_path / "missing-config.toml",
    )

    config = load_config()

    assert config.base_url == "https://llm-gateway.carizon.work/v1"
    assert config.api_key == "sk-local"
    assert config.model == "deepseek-v4-pro-direct"


def test_translator_envs_allow_disabling_stream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_TRANSLATE_STREAM", "false")
    config = SkillConfig(
        provider="openai",
        base_url="https://example.invalid/v1",
        api_key="sk-test",
        model="demo-model",
        output_root=DEFAULT_OUTPUT_ROOT,
    )

    assert config.translator_envs()["OPENAI_STREAM"] == "false"


def test_load_config_uses_openai_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PDF_TRANSLATE_BASE_URL", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")

    config = load_config()

    assert config.base_url == "https://openai.invalid/v1"
    assert config.api_key == "sk-openai"
    assert config.model == DEFAULT_MODEL
    assert config.output_root == DEFAULT_OUTPUT_ROOT


def test_load_config_uses_codex_azure_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    codex_config = tmp_path / "config.toml"
    codex_config.write_text(
        """
model_provider = "azure"
model = "gpt-4.4"

[model_providers.azure]
base_url = "https://example-resource.openai.azure.com/openai"
env_key = "AZURE_OPENAI_API_KEY"
query_params = { api-version = "2025-04-01-preview" }
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")
    monkeypatch.setattr("pdf_cn_translate_skill.config.DEFAULT_CODEX_CONFIG", codex_config)
    monkeypatch.delenv("PDF_TRANSLATE_BASE_URL", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = load_config()

    assert config.provider == "azure-openai"
    assert config.base_url == "https://example-resource.openai.azure.com"
    assert config.api_key == "azure-key"
    assert config.model == "gpt-4.4"
    assert config.api_version == "2025-04-01-preview"


def test_load_config_can_force_codex_litellm_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    codex_config = tmp_path / "config.toml"
    codex_config.write_text(
        """
model_provider = "azure"
model = "gpt-5.4"

[model_providers.azure]
base_url = "https://example-resource.openai.azure.com/openai"
env_key = "AZURE_OPENAI_API_KEY"
query_params = { api-version = "2025-04-01-preview" }

[model_providers.litellm]
base_url = "https://llm-gateway.example.com/v1"
env_key = "LITELLM_API_KEY"
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("LITELLM_API_KEY", "litellm-key")
    monkeypatch.setenv("PDF_TRANSLATE_PROVIDER", "litellm")
    monkeypatch.setenv("PDF_TRANSLATE_MODEL", "gpt-5.4-mini")
    monkeypatch.setattr("pdf_cn_translate_skill.config.DEFAULT_CODEX_CONFIG", codex_config)
    monkeypatch.delenv("PDF_TRANSLATE_BASE_URL", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = load_config()

    assert config.provider == "openai"
    assert config.base_url == "https://llm-gateway.example.com/v1"
    assert config.api_key == "litellm-key"
    assert config.model == "gpt-5.4-mini"


def test_load_config_rejects_litellm_key_without_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PDF_TRANSLATE_BASE_URL", raising=False)
    monkeypatch.delenv("PDF_TRANSLATE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setenv("LITELLM_API_KEY", "sk-lite")
    monkeypatch.setattr(
        "pdf_cn_translate_skill.config.DEFAULT_CODEX_CONFIG",
        Path("/tmp/definitely-missing-codex-config.toml"),
    )

    with pytest.raises(ValueError, match="Set PDF_TRANSLATE_BASE_URL"):
        load_config()


def test_load_config_defaults_to_codex_without_an_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for name in ("PDF_TRANSLATE_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY",
                 "PDF_TRANSLATE_PROVIDER", "PDF_TRANSLATE_OUTPUT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("pdf_cn_translate_skill.config.DEFAULT_CODEX_CONFIG", tmp_path / "missing.toml")
    monkeypatch.setenv("PDF_TRANSLATE_BASE_URL", "https://old.example.invalid/v1")
    monkeypatch.chdir(tmp_path)

    config = load_config()

    assert config.provider == "codex"
    assert config.translator_envs() == {}
    assert config.output_root == tmp_path / "outputs" / "pdf_cn"
    with pytest.raises(ValueError, match="Missing API key"):
        load_config("openai")


def test_cli_can_force_codex_over_configured_api_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_TRANSLATE_API_KEY", "old-key")
    monkeypatch.setenv("PDF_TRANSLATE_BASE_URL", "https://old.example.invalid/v1")
    monkeypatch.setenv("PDF_TRANSLATE_PROVIDER", "openai")
    monkeypatch.setattr("pdf_cn_translate_skill.config._load_codex_config", lambda: None)

    args = build_parser().parse_args(["--provider", "codex", "example.pdf"])

    assert load_config().api_key == "old-key"
    assert load_config(args.provider).provider == "codex"
    assert load_config(args.provider).translator_envs() == {}


@pytest.fixture
def codex_translator(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("pdf_cn_translate_skill.codex_translation.shutil.which", lambda _: "/fake/codex")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-passed")

    def login_status(args, **kwargs):
        assert args[-2:] == ["login", "status"]
        assert "OPENAI_API_KEY" not in kwargs["env"]
        return subprocess.CompletedProcess(args, 0, "Logged in using ChatGPT\n", "")

    monkeypatch.setattr("pdf_cn_translate_skill.codex_translation.subprocess.run", login_status)
    translator = CodexTranslator()
    cache: dict[str, str] = {}
    monkeypatch.setattr(translator.cache, "get", cache.get)
    monkeypatch.setattr(translator.cache, "set", cache.__setitem__)
    return translator, cache


def test_codex_batches_uncached_segments_and_reuses_validated_results(codex_translator, monkeypatch: pytest.MonkeyPatch):
    translator, cache = codex_translator
    calls = []

    def translate(args, **kwargs):
        calls.append(args)
        assert "--ignore-user-config" in args
        assert args[args.index("--sandbox") + 1] == "read-only"
        payload = json.loads(kwargs["input"].split("\n\nDocument segments:\n")[1])
        assert payload == [{"id": 0, "text": "Figure {v1}"}, {"id": 1, "text": "Results"}]
        path = Path(args[args.index("--output-last-message") + 1])
        path.write_text(json.dumps({"translations": [
            {"id": 1, "text": "结果"}, {"id": 0, "text": "图 {v1}"},
        ]}), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("pdf_cn_translate_skill.codex_translation.subprocess.run", translate)
    segments = ["Figure {v1}", "{v2}", "", "Results", "Figure {v1}"]

    assert translator.translate_batch(segments) == ["图 {v1}", "{v2}", "", "结果", "图 {v1}"]
    assert translator.translate_batch(["Results"]) == ["结果"]
    assert cache == {"Figure {v1}": "图 {v1}", "Results": "结果"}
    assert len(calls) == 1


@pytest.mark.parametrize(("response", "error"), [
    ({"translations": []}, "incomplete batch"),
    ({"translations": [{"id": 0, "text": "图"}]}, "changed formula placeholders"),
])
def test_codex_rejects_invalid_output_without_caching(codex_translator, monkeypatch: pytest.MonkeyPatch, response, error):
    translator, cache = codex_translator

    def translate(args, **kwargs):
        output = Path(args[args.index("--output-last-message") + 1])
        output.write_text(json.dumps(response), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("pdf_cn_translate_skill.codex_translation.subprocess.run", translate)

    with pytest.raises(CodexTranslationError, match=error):
        translator.translate_batch(["Figure {v1}"])
    assert cache == {}


def test_codex_usage_limit_is_reported_without_retry(codex_translator, monkeypatch: pytest.MonkeyPatch):
    translator, cache = codex_translator
    calls = []

    def translate(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "Error: usage limit reached")

    monkeypatch.setattr("pdf_cn_translate_skill.codex_translation.subprocess.run", translate)

    with pytest.raises(CodexTranslationError, match="usage or rate limit"):
        translator.translate_batch(["Figure {v1}"])
    assert len(calls) == 1
    assert cache == {}


def test_source_helpers_handle_url_and_local_names():
    assert is_url("https://arxiv.org/pdf/2501.09747")
    assert not is_url("/tmp/demo.pdf")
    assert sanitize_stem("FAST: paper.pdf") == "FAST-paper"
    assert resolve_source_label("https://arxiv.org/pdf/2501.09747") == "2501.09747"
    assert resolve_source_label("/tmp/my paper.pdf") == "my-paper"


def test_parse_pages_supports_single_and_ranges():
    assert _parse_pages(None) is None
    assert _parse_pages("1,3-5") == [0, 2, 3, 4]


def test_default_prompt_preserves_author_names_and_affiliations():
    translator = BaseTranslator("en", "zh", "demo", ignore_cache=True)

    message = translator.prompt("John Doe, OpenAI")[0]["content"]

    assert "Do not translate text inside pseudocode or algorithm blocks." in message
    assert "Do not translate references or bibliography entries." in message
    assert "Do not translate personal names in author bylines." in message
    assert (
        "Do not translate organization or institution names in author affiliations."
        in message
    )
    assert "Do not translate email addresses." in message
    assert "Do not translate ORCID identifiers." in message
    assert "Do not translate laboratory abbreviations or lab acronyms." in message


@pytest.mark.parametrize("model_name", ["deepseek-v4-pro", "deepseek-v4-pro-direct"])
def test_deepseek_v4_pro_family_forces_non_streaming(
    monkeypatch: pytest.MonkeyPatch, model_name: str
):
    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.openai.OpenAI",
        DummyClient,
    )
    translator = OpenAITranslator(
        "en",
        "zh",
        model_name,
        envs={
            "OPENAI_BASE_URL": "https://llm-gateway.example.com/v1",
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": model_name,
            "OPENAI_STREAM": "true",
        },
        ignore_cache=True,
    )

    assert translator.stream is False


@pytest.mark.parametrize("model_name", ["deepseek-v4-pro", "deepseek-v4-pro-direct"])
def test_deepseek_v4_pro_family_retries_intermittent_auth_errors(
    monkeypatch: pytest.MonkeyPatch, model_name: str
):
    class DummyAuthError(Exception):
        pass

    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.openai.AuthenticationError",
        DummyAuthError,
    )

    class DummyClient:
        def __init__(self, *args, **kwargs):
            self.calls = 0
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise DummyAuthError("Incorrect API key provided")
            return type(
                "Response",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {"message": type("Message", (), {"content": "OK"})()},
                        )()
                    ]
                },
            )()

    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.openai.OpenAI",
        DummyClient,
    )
    slept: list[int] = []
    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.time.sleep",
        lambda seconds: slept.append(seconds),
    )
    translator = OpenAITranslator(
        "en",
        "zh",
        model_name,
        envs={
            "OPENAI_BASE_URL": "https://llm-gateway.example.com/v1",
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": model_name,
            "OPENAI_STREAM": "true",
            "OPENAI_AUTH_RETRY_ATTEMPTS": "4",
            "OPENAI_AUTH_RETRY_WAIT_SECONDS": "2",
        },
        ignore_cache=True,
    )

    assert translator.do_translate("hello") == "OK"
    assert translator.client.calls == 3
    assert slept == [2, 4]


def test_non_deepseek_auth_error_does_not_retry(monkeypatch: pytest.MonkeyPatch):
    class DummyAuthError(Exception):
        pass

    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.openai.AuthenticationError",
        DummyAuthError,
    )

    class DummyClient:
        def __init__(self, *args, **kwargs):
            self.calls = 0
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            self.calls += 1
            raise DummyAuthError("Incorrect API key provided")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.openai.OpenAI",
        DummyClient,
    )
    slept: list[int] = []
    monkeypatch.setattr(
        "pdf_cn_translate_skill.vendor.pdf2zh_core.translator.time.sleep",
        lambda seconds: slept.append(seconds),
    )
    translator = OpenAITranslator(
        "en",
        "zh",
        "qwen3.7-max",
        envs={
            "OPENAI_BASE_URL": "https://llm-gateway.example.com/v1",
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": "qwen3.7-max",
        },
        ignore_cache=True,
    )

    with pytest.raises(DummyAuthError):
        translator.do_translate("hello")
    assert translator.client.calls == 1
    assert slept == []


def test_cli_exposes_thread_argument():
    from pdf_cn_translate_skill.cli import build_parser

    args = build_parser().parse_args(["demo.pdf", "--thread", "8"])

    assert args.thread == 8


def test_cli_defaults_thread_to_one():
    from pdf_cn_translate_skill.cli import build_parser

    args = build_parser().parse_args(["demo.pdf"])

    assert args.thread == 1


def test_build_dual_document_helpers():
    source_doc = _make_doc(200, 300, "source")
    translated_doc = _make_doc(200, 300, "translated")

    assert validate_dual_layout("interleaved") == "interleaved"
    dual_doc = build_dual_document(source_doc, translated_doc)

    assert dual_doc.page_count == 2


def test_build_dual_document_rejects_mismatch():
    source_doc = _make_doc(200, 300, "source")
    translated_doc = _make_doc(200, 300, "translated")
    translated_doc.new_page(width=200, height=300)

    with pytest.raises(ValueError):
        build_dual_document(source_doc, translated_doc)


def test_service_writes_fixed_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.service.translate_stream",
        lambda *args, **kwargs: (b"translated-pdf", b"side-by-side-pdf"),
    )
    monkeypatch.setattr(
        PdfCnTranslateService,
        "_load_model",
        lambda self: object(),
    )
    config = load_config_from_values(output_root=tmp_path / "out")
    service = PdfCnTranslateService(config=config)

    result = service.translate(str(pdf_path))

    assert isinstance(result, TranslationResult)
    assert result.translated_pdf.read_bytes() == b"translated-pdf"
    assert result.side_by_side_pdf.read_bytes() == b"side-by-side-pdf"
    assert result.translated_pdf.name == "translated_zh_cn.pdf"
    assert result.side_by_side_pdf.name == "side_by_side_zh_cn.pdf"
    assert result.output_dir == tmp_path / "out" / "demo"


def test_service_uses_azure_service_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured: dict[str, object] = {}

    def fake_translate_stream(*args, **kwargs):
        captured["service"] = kwargs["service"]
        return (b"translated", b"dual")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.service.translate_stream",
        fake_translate_stream,
    )
    monkeypatch.setattr(PdfCnTranslateService, "_load_model", lambda self: object())
    config = load_config_from_values(output_root=tmp_path / "out", provider="azure-openai")
    service = PdfCnTranslateService(config=config)

    service.translate(str(pdf_path))

    assert captured["service"] == "azure-openai"


def test_service_passes_thread_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured: dict[str, object] = {}

    def fake_translate_stream(*args, **kwargs):
        captured["thread"] = kwargs["thread"]
        return (b"translated", b"dual")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.service.translate_stream",
        fake_translate_stream,
    )
    monkeypatch.setattr(PdfCnTranslateService, "_load_model", lambda self: object())
    config = load_config_from_values(output_root=tmp_path / "out")
    service = PdfCnTranslateService(config=config, thread_count=8)

    service.translate(str(pdf_path))

    assert captured["thread"] == 8


def test_service_defaults_thread_count_to_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured: dict[str, object] = {}

    def fake_translate_stream(*args, **kwargs):
        captured["thread"] = kwargs["thread"]
        return (b"translated", b"dual")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.service.translate_stream",
        fake_translate_stream,
    )
    monkeypatch.setattr(PdfCnTranslateService, "_load_model", lambda self: object())
    config = load_config_from_values(output_root=tmp_path / "out")
    service = PdfCnTranslateService(config=config)

    service.translate(str(pdf_path))

    assert captured["thread"] == 1


def test_service_uses_side_by_side_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured: dict[str, object] = {}

    def fake_translate_stream(*args, **kwargs):
        captured["dual_layout"] = kwargs["dual_layout"]
        return (b"translated", b"dual")

    monkeypatch.setattr(
        "pdf_cn_translate_skill.service.translate_stream",
        fake_translate_stream,
    )
    monkeypatch.setattr(PdfCnTranslateService, "_load_model", lambda self: object())
    config = load_config_from_values(output_root=tmp_path / "out")
    service = PdfCnTranslateService(config=config)

    service.translate(str(pdf_path))

    assert captured["dual_layout"] == "side-by-side"


def load_config_from_values(output_root: Path, provider: str = "openai"):
    class _Config:
        base_url = "https://example.invalid/v1"
        api_key = "sk-test"
        model = "gpt-5.4-mini"
        api_version = "2025-04-01-preview"

        def __init__(self, root: Path):
            self.output_root = root
            self.provider = provider

        def translator_envs(self) -> dict[str, str]:
            if self.provider == "azure-openai":
                return {
                    "AZURE_OPENAI_BASE_URL": "https://example.invalid",
                    "AZURE_OPENAI_API_KEY": "sk-test",
                    "AZURE_OPENAI_MODEL": "gpt-4.4",
                    "AZURE_OPENAI_API_VERSION": self.api_version,
                }
            return {
                "OPENAI_BASE_URL": "https://example.invalid/v1",
                "OPENAI_API_KEY": "sk-test",
                "OPENAI_MODEL": "gpt-5.4-mini",
                "OPENAI_STREAM": "true",
            }

    return _Config(output_root)
