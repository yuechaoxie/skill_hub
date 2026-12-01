---
name: pdf-cn-translate
description: Translate a PDF from a local path or URL into a Chinese PDF plus a side-by-side bilingual PDF using the vendored pdfmathtranslate core without any GUI.
---

# PDF CN Translate

Use this skill when the user wants a scientific PDF translated into Chinese while preserving layout and also wants a side-by-side bilingual PDF.

## What this skill provides

- `scripts/translate_pdf.py`: command-line entrypoint
- `python/pdf_cn_translate_skill/`: local wrapper around the vendored core modules
- `references/upstream.md`: upstream source and pinned commit
- `references/upstream.LICENSE`: upstream license copy

## Runtime Rules

- Accept exactly one input PDF source per run.
- Support:
  - a local PDF path
  - a public PDF URL
- Support `--thread <n>` for multi-threaded API translation. Codex translates paragraphs in batches.
- Default thread count is `1` for safer gateway compatibility.
- Write outputs under `PDF_TRANSLATE_OUTPUT_ROOT/<doc-stem>/` when configured. Codex defaults to `./outputs/pdf_cn/<doc-stem>/`. API mode uses the legacy output root.
- Always produce:
  - `translated_zh_cn.pdf`
  - `side_by_side_zh_cn.pdf`
- Do not start any GUI or install `gradio`.
- The target language is Simplified Chinese. API mode defaults to `deepseek-v4-pro-direct`, and subscription mode uses the Codex CLI default model.
- Text inside pseudocode or algorithm blocks must stay untranslated.
- References and bibliography sections must stay untranslated.
- In author bylines and affiliations, personal names and institution names must stay untranslated.
- Email addresses, ORCID identifiers, and laboratory abbreviations must also stay untranslated.
- Successful segment translations are cached locally. Re-running the same command resumes from cache instead of retranslating finished segments.
- For `deepseek-v4-pro`-family routes, the skill disables streaming and applies limited retries on intermittent 401 auth failures.

## Environment

Use the `.venv/bin/python` interpreter in the skill directory. The skill loads `.env` from that directory, and shell variables take precedence.

- **Codex subscription.** Install the Codex CLI and sign in with ChatGPT using `codex login`. With no API credentials configured, the skill automatically uses the saved login. Use `--provider codex` or `PDF_TRANSLATE_PROVIDER=codex` to select the subscription even when API credentials are configured. Subscription limits apply.
- **API credentials.** Set `PDF_TRANSLATE_BASE_URL` and `PDF_TRANSLATE_API_KEY`, or use the compatible `OPENAI_BASE_URL` and `OPENAI_API_KEY` variables. If using `LITELLM_API_KEY`, configure the gateway URL as well. `PDF_TRANSLATE_MODEL` and `PDF_TRANSLATE_STREAM` apply to API mode. Remove the Codex override to use the API credentials by default again.
- **Both modes.** `PDF_TRANSLATE_OUTPUT_ROOT` and `NOTO_FONT_PATH` are optional. `--provider` takes precedence over `PDF_TRANSLATE_PROVIDER`.

## Usage

From the skill directory:

```bash
PYTHONPATH=python .venv/bin/python scripts/translate_pdf.py /path/to/file.pdf
```

Use the Codex subscription explicitly:

```bash
PYTHONPATH=python .venv/bin/python scripts/translate_pdf.py --provider codex /path/to/file.pdf
```

## Validation

- `PYTHONPATH=python .venv/bin/python -m pytest tests/test_pdf_cn_translate_skill.py`
- Run one local smoke test and confirm both target PDFs exist.
