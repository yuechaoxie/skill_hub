from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path(
    "/Users/05RMX5O/workspace/my_codex_skill_hub/outputs/pdf_cn"
)
DEFAULT_MODEL = "deepseek-v4-pro-direct"
DEFAULT_CODEX_CONFIG = Path("~/.codex/config.toml").expanduser()
SKILL_ROOT = Path(__file__).resolve().parents[2]
LOCAL_ENV_FILE = SKILL_ROOT / ".env"


@dataclass(frozen=True)
class SkillConfig:
    provider: str
    base_url: str
    api_key: str
    model: str
    output_root: Path
    api_version: str | None = None

    def translator_envs(self) -> dict[str, str]:
        if self.provider == "codex":
            return {}
        if self.provider == "azure-openai":
            envs = {
                "AZURE_OPENAI_BASE_URL": self.base_url,
                "AZURE_OPENAI_API_KEY": self.api_key,
                "AZURE_OPENAI_MODEL": self.model,
            }
            if self.api_version:
                envs["AZURE_OPENAI_API_VERSION"] = self.api_version
            return envs

        local_env = _load_local_env()
        return {
            "OPENAI_BASE_URL": self.base_url,
            "OPENAI_API_KEY": self.api_key,
            "OPENAI_MODEL": self.model,
            "OPENAI_STREAM": (
                _clean_env("PDF_TRANSLATE_STREAM", local_env)
                or _clean_env("OPENAI_STREAM", local_env)
                or "true"
            ),
        }


def _clean_env(name: str, local_env: dict[str, str] | None = None) -> str | None:
    value = os.getenv(name)
    if value is None and local_env is not None:
        value = local_env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _strip_optional_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _load_local_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if not LOCAL_ENV_FILE.exists():
        return values

    for raw_line in LOCAL_ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        key = name.strip()
        if not key:
            continue
        values[key] = _strip_optional_quotes(value.strip())
    return values


def _load_codex_config() -> dict | None:
    path = DEFAULT_CODEX_CONFIG
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _normalize_azure_endpoint(base_url: str) -> str:
    return base_url.removesuffix("/").removesuffix("/openai")


def _load_from_codex_provider(
    selected_provider: str | None = None,
    local_env: dict[str, str] | None = None,
) -> dict[str, str] | None:
    config = _load_codex_config()
    if not config:
        return None

    provider_key = selected_provider or config.get("model_provider")
    providers = config.get("model_providers", {})
    provider = providers.get(provider_key, {})
    if not provider:
        return None

    env_key = provider.get("env_key")
    api_key = _clean_env(env_key, local_env) if env_key else None
    if not api_key:
        return None

    raw_base_url = provider.get("base_url")
    if not raw_base_url:
        return None

    model = config.get("model") or DEFAULT_MODEL
    if provider_key == "azure":
        query_params = provider.get("query_params", {})
        return {
            "provider": "azure-openai",
            "base_url": _normalize_azure_endpoint(raw_base_url),
            "api_key": api_key,
            "model": model,
            "api_version": query_params.get("api-version", "2024-06-01"),
        }

    return {
        "provider": "openai",
        "base_url": raw_base_url,
        "api_key": api_key,
        "model": model,
    }


def _resolve_base_url(local_env: dict[str, str]) -> str:
    preferred = _clean_env("PDF_TRANSLATE_BASE_URL", local_env)
    if preferred:
        return preferred

    openai_base = _clean_env("OPENAI_BASE_URL", local_env)
    if openai_base:
        return openai_base

    litellm_base = _clean_env("LITELLM_BASE_URL", local_env)
    if litellm_base:
        return litellm_base

    if _clean_env("LITELLM_API_KEY", local_env):
        raise ValueError(
            "Found LITELLM_API_KEY but no base URL. Set PDF_TRANSLATE_BASE_URL."
        )

    return "https://api.openai.com/v1"


def _resolve_api_key(local_env: dict[str, str]) -> str | None:
    for name in ("PDF_TRANSLATE_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY"):
        value = _clean_env(name, local_env)
        if value:
            return value
    return None


def _codex_subscription_config(local_env: dict[str, str]) -> SkillConfig:
    output_root = _clean_env("PDF_TRANSLATE_OUTPUT_ROOT", local_env)
    return SkillConfig(
        provider="codex",
        base_url="",
        api_key="",
        model="",
        output_root=Path(output_root).expanduser() if output_root else Path.cwd() / "outputs" / "pdf_cn",
    )


def load_config(provider: str | None = None) -> SkillConfig:
    local_env = _load_local_env()
    provider_override = provider or _clean_env("PDF_TRANSLATE_PROVIDER", local_env)
    if provider_override == "codex":
        return _codex_subscription_config(local_env)
    api_version_override = _clean_env("PDF_TRANSLATE_API_VERSION", local_env)
    explicit_transport_env = any(
        _clean_env(name, local_env)
        for name in (
            "PDF_TRANSLATE_BASE_URL",
            "PDF_TRANSLATE_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "LITELLM_BASE_URL",
        )
    )
    codex_provider = _load_from_codex_provider(provider_override, local_env)

    if provider_override == "azure-openai":
        base_url = _clean_env("PDF_TRANSLATE_BASE_URL", local_env) or (
            codex_provider["base_url"] if codex_provider else None
        )
        api_key = _clean_env("PDF_TRANSLATE_API_KEY", local_env) or (
            codex_provider["api_key"] if codex_provider else None
        )
        model = _clean_env("PDF_TRANSLATE_MODEL", local_env) or (
            codex_provider["model"] if codex_provider else DEFAULT_MODEL
        )
        api_version = api_version_override or (
            codex_provider.get("api_version") if codex_provider else "2024-06-01"
        )
        if not base_url or not api_key:
            raise ValueError(
                "Azure provider requires PDF_TRANSLATE_BASE_URL and PDF_TRANSLATE_API_KEY."
            )
        output_root = Path(
            _clean_env("PDF_TRANSLATE_OUTPUT_ROOT", local_env) or DEFAULT_OUTPUT_ROOT
        ).expanduser()
        return SkillConfig(
            provider="azure-openai",
            base_url=_normalize_azure_endpoint(base_url),
            api_key=api_key,
            model=model,
            output_root=output_root,
            api_version=api_version,
        )

    if provider_override in {"litellm", "openai"} and codex_provider:
        output_root = Path(
            _clean_env("PDF_TRANSLATE_OUTPUT_ROOT", local_env) or DEFAULT_OUTPUT_ROOT
        ).expanduser()
        return SkillConfig(
            provider="openai",
            base_url=_clean_env("PDF_TRANSLATE_BASE_URL", local_env)
            or codex_provider["base_url"],
            api_key=_clean_env("PDF_TRANSLATE_API_KEY", local_env)
            or codex_provider["api_key"],
            model=_clean_env("PDF_TRANSLATE_MODEL", local_env)
            or codex_provider["model"],
            output_root=output_root,
            api_version=api_version_override or codex_provider.get("api_version"),
        )

    if codex_provider and provider_override is None and not explicit_transport_env:
        output_root = Path(
            _clean_env("PDF_TRANSLATE_OUTPUT_ROOT", local_env) or DEFAULT_OUTPUT_ROOT
        ).expanduser()
        return SkillConfig(
            provider=codex_provider["provider"],
            base_url=codex_provider["base_url"],
            api_key=codex_provider["api_key"],
            model=_clean_env("PDF_TRANSLATE_MODEL", local_env)
            or codex_provider["model"],
            output_root=output_root,
            api_version=api_version_override or codex_provider.get("api_version"),
        )

    api_key = _resolve_api_key(local_env)
    if api_key is None:
        if provider_override is None:
            return _codex_subscription_config(local_env)
        raise ValueError("Missing API key. Set PDF_TRANSLATE_API_KEY or OPENAI_API_KEY.")
    base_url = _resolve_base_url(local_env)
    model = _clean_env("PDF_TRANSLATE_MODEL", local_env) or DEFAULT_MODEL
    output_root = Path(
        _clean_env("PDF_TRANSLATE_OUTPUT_ROOT", local_env) or DEFAULT_OUTPUT_ROOT
    ).expanduser()
    return SkillConfig(
        provider=provider_override or "openai",
        base_url=base_url,
        api_key=api_key,
        model=model,
        output_root=output_root,
        api_version=api_version_override,
    )
