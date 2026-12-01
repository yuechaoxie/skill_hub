from __future__ import annotations

import logging
import re
import time
import unicodedata
from copy import copy
from string import Template
from typing import cast

import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .cache import TranslationCache

logger = logging.getLogger(__name__)


def remove_control_characters(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")


class BaseTranslator:
    name = "base"
    envs: dict[str, str | None] = {}
    lang_map: dict[str, str] = {}
    CustomPrompt = False

    def __init__(self, lang_in: str, lang_out: str, model: str, ignore_cache: bool):
        self.lang_in = self.lang_map.get(lang_in.lower(), lang_in)
        self.lang_out = self.lang_map.get(lang_out.lower(), lang_out)
        self.model = model
        self.ignore_cache = ignore_cache
        self.cache = TranslationCache(
            self.name,
            {
                "lang_in": self.lang_in,
                "lang_out": self.lang_out,
                "model": model,
            },
        )

    def set_envs(self, envs: dict[str, str] | None) -> None:
        self.envs = copy(self.envs)
        if envs:
            self.envs.update(envs)

    def add_cache_impact_parameters(self, key: str, value) -> None:
        self.cache.add_params(key, value)

    def translate(self, text: str, ignore_cache: bool = False) -> str:
        if not (self.ignore_cache or ignore_cache):
            cached = self.cache.get(text)
            if cached is not None:
                return cached

        translated = self.do_translate(text)
        self.cache.set(text, translated)
        return translated

    def do_translate(self, text: str) -> str:
        raise NotImplementedError

    def prompt(
        self, text: str, prompt_template: Template | None = None
    ) -> list[dict[str, str]]:
        try:
            return [
                {
                    "role": "user",
                    "content": cast(Template, prompt_template).safe_substitute(
                        {
                            "lang_in": self.lang_in,
                            "lang_out": self.lang_out,
                            "text": text,
                        }
                    ),
                }
            ]
        except AttributeError:
            pass
        except Exception:
            logger.exception("Error parsing prompt, use the default prompt.")

        return [
            {
                "role": "user",
                "content": (
                    "You are a professional, authentic machine translation engine. "
                    "Only Output the translated text, do not include any other text.\n\n"
                    f"{self.translation_instructions()} "
                    "Output translation directly without any additional text.\n\n"
                    f"Source Text: {text}\n\nTranslated Text:"
                ),
            }
        ]

    def translation_instructions(self) -> str:
        return (
            f"Translate the following markdown source text to {self.lang_out}. "
            "Keep the formula notation {v*} unchanged. "
            "Do not translate text inside pseudocode or algorithm blocks. "
            "Do not translate references or bibliography entries. "
            "Do not translate personal names in author bylines. "
            "Do not translate organization or institution names in author affiliations. "
            "Do not translate email addresses. "
            "Do not translate ORCID identifiers. "
            "Do not translate laboratory abbreviations or lab acronyms."
        )

    def get_rich_text_left_placeholder(self, idx: int) -> str:
        return f"<b{idx}>"

    def get_rich_text_right_placeholder(self, idx: int) -> str:
        return f"</b{idx}>"

    def get_formular_placeholder(self, idx: int) -> str:
        return self.get_rich_text_left_placeholder(idx) + self.get_rich_text_right_placeholder(idx)


class OpenAITranslator(BaseTranslator):
    name = "openai"
    envs = {
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "OPENAI_API_KEY": None,
        "OPENAI_MODEL": "gpt-5.4-mini",
        "OPENAI_STREAM": "true",
        "OPENAI_STOP_TOKENS": "",
        "OPENAI_MAX_TOKENS": -1,
        "OPENAI_AUTH_RETRY_ATTEMPTS": "6",
        "OPENAI_AUTH_RETRY_WAIT_SECONDS": "5",
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in: str,
        lang_out: str,
        model: str | None,
        base_url: str | None = None,
        api_key: str | None = None,
        envs: dict[str, str] | None = None,
        prompt: Template | None = None,
        ignore_cache: bool = False,
        stop_tokens: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.set_envs(envs)
        if not model:
            model = str(self.envs["OPENAI_MODEL"])
        super().__init__(lang_in, lang_out, model, ignore_cache)

        stop_tokens = (
            stop_tokens
            if stop_tokens is not None
            else str(self.envs.get("OPENAI_STOP_TOKENS") or "").split()
        )
        max_tokens = (
            max_tokens
            if max_tokens is not None
            else int(self.envs.get("OPENAI_MAX_TOKENS") or -1)
        )
        self.options: dict[str, object] = {"temperature": 0}
        if stop_tokens:
            self.options["stop"] = stop_tokens
        if max_tokens > 0:
            self.options["max_tokens"] = max_tokens

        resolved_base_url = base_url or str(self.envs["OPENAI_BASE_URL"])
        resolved_api_key = api_key or str(self.envs["OPENAI_API_KEY"])
        self.client = openai.OpenAI(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("temperature", self.options["temperature"])
        self.add_cache_impact_parameters("stop", self.options.get("stop"))
        self.add_cache_impact_parameters("max_tokens", self.options.get("max_tokens"))
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))
        self.think_filter_regex = re.compile(
            r"^<think>.+?\n*(</think>|\n)*(</think>)\n*",
            flags=re.DOTALL,
        )
        self.stream = str(self.envs.get("OPENAI_STREAM", "true")).lower() == "true"
        # The current deepseek-v4-pro gateway routes reject streamed chat
        # completions with auth errors, while non-streaming requests succeed.
        if self._is_deepseek_v4_pro_family():
            self.stream = False

    @retry(
        retry=retry_if_exception_type(openai.RateLimitError),
        stop=stop_after_attempt(100),
        wait=wait_exponential(multiplier=1, min=1, max=15),
    )
    def do_translate(self, text: str) -> str:
        attempts = self._auth_retry_attempts()
        for attempt in range(1, attempts + 1):
            try:
                response = self._request_completion(text)
                content = self._extract_response_content(response).strip()
                content = self.think_filter_regex.sub("", content).strip()
                return remove_control_characters(content)
            except openai.AuthenticationError as exc:
                if not self._should_retry_auth_error(exc, attempt, attempts):
                    raise
                wait_seconds = self._auth_retry_wait_seconds(attempt)
                logger.warning(
                    "Retryable auth error for %s on attempt %s/%s, sleeping %ss.",
                    self.model,
                    attempt,
                    attempts,
                    wait_seconds,
                )
                time.sleep(wait_seconds)

        raise RuntimeError("Authentication retry loop exhausted unexpectedly.")

    def _request_completion(self, text: str):
        return self.client.chat.completions.create(
            model=self.model,
            **self.options,
            messages=self.prompt(text, self.prompttext),
            stream=self.stream,
        )

    def _extract_response_content(self, response) -> str:
        if self.stream:
            chunks: list[str] = []
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            return "".join(chunks)
        return response.choices[0].message.content or ""

    def _auth_retry_attempts(self) -> int:
        raw = str(self.envs.get("OPENAI_AUTH_RETRY_ATTEMPTS") or "6")
        try:
            return max(1, int(raw))
        except ValueError:
            return 6

    def _auth_retry_wait_seconds(self, attempt: int) -> int:
        raw = str(self.envs.get("OPENAI_AUTH_RETRY_WAIT_SECONDS") or "5")
        try:
            base = max(1, int(raw))
        except ValueError:
            base = 5
        return min(base * attempt, 60)

    def _should_retry_auth_error(
        self,
        exc: openai.AuthenticationError,
        attempt: int,
        attempts: int,
    ) -> bool:
        if not self._is_deepseek_v4_pro_family():
            return False
        if attempt >= attempts:
            return False
        message = str(exc)
        return "Incorrect API key provided" in message

    def _is_deepseek_v4_pro_family(self) -> bool:
        return self.model == "deepseek-v4-pro" or self.model.startswith(
            "deepseek-v4-pro-"
        )

    def get_formular_placeholder(self, idx: int) -> str:
        return "{{v" + str(idx) + "}}"

    def get_rich_text_left_placeholder(self, idx: int) -> str:
        return self.get_formular_placeholder(idx)

    def get_rich_text_right_placeholder(self, idx: int) -> str:
        return self.get_formular_placeholder(idx + 1)


class AzureOpenAITranslator(BaseTranslator):
    name = "azure-openai"
    envs = {
        "AZURE_OPENAI_BASE_URL": None,
        "AZURE_OPENAI_API_KEY": None,
        "AZURE_OPENAI_MODEL": "gpt-5.4-mini",
        "AZURE_OPENAI_API_VERSION": "2024-06-01",
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in: str,
        lang_out: str,
        model: str | None,
        envs: dict[str, str] | None = None,
        prompt: Template | None = None,
        ignore_cache: bool = False,
    ) -> None:
        self.set_envs(envs)
        if not model:
            model = str(self.envs["AZURE_OPENAI_MODEL"])
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.options: dict[str, object] = {"temperature": 0}
        self.client = openai.AzureOpenAI(
            azure_endpoint=str(self.envs["AZURE_OPENAI_BASE_URL"]),
            azure_deployment=self.model,
            api_version=str(self.envs["AZURE_OPENAI_API_VERSION"]),
            api_key=str(self.envs["AZURE_OPENAI_API_KEY"]),
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("temperature", self.options["temperature"])
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))

    def do_translate(self, text: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            **self.options,
            messages=self.prompt(text, self.prompttext),
        )
        content = (response.choices[0].message.content or "").strip()
        return remove_control_characters(content)

    def get_formular_placeholder(self, idx: int) -> str:
        return "{{v" + str(idx) + "}}"

    def get_rich_text_left_placeholder(self, idx: int) -> str:
        return self.get_formular_placeholder(idx)

    def get_rich_text_right_placeholder(self, idx: int) -> str:
        return self.get_formular_placeholder(idx + 1)
