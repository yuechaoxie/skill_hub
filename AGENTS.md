# Repository Guidelines

## Project Structure

`pdf-cn-translate/` contains the command-line skill for translating scientific PDFs into Chinese. Its `SKILL.md` documents the runtime contract. The entry point is `scripts/translate_pdf.py`, and the wrapper lives in `python/pdf_cn_translate_skill/`. Keep CLI parsing, configuration, input handling, and translation orchestration in their respective wrapper modules. The vendored translation engine lives in `python/pdf_cn_translate_skill/vendor/pdf2zh_core/`. See `references/` for the upstream revision and license. Tests live in `tests/` and generate small PDFs with PyMuPDF.

## Local Development

From the repository root, enter `pdf-cn-translate/` and set up a Python 3.12 virtual environment. The skill runs directly from source.

```sh
cd pdf-cn-translate
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=python .venv/bin/python -m pytest tests/
```

To smoke-test the CLI, configure credentials using `.env.example` and run `PYTHONPATH=python PDF_TRANSLATE_OUTPUT_ROOT=./outputs .venv/bin/python scripts/translate_pdf.py /path/to/paper.pdf`. Check that the document's output directory contains both `translated_zh_cn.pdf` and `side_by_side_zh_cn.pdf`.

## Coding Style

Use four spaces for Python indentation, `snake_case` for functions and modules, `PascalCase` for classes, and type annotations consistent with nearby wrapper code. Keep wrapper-specific changes out of the vendored engine where possible. Keep local credentials, virtual environments, caches, and generated PDFs out of commits.

## Testing

Add regression cases to `tests/test_pdf_cn_translate_skill.py` with descriptive `test_*` names. Follow the existing pytest patterns using `monkeypatch` and `tmp_path` to isolate configuration and stub translation calls. For changes to PDF layout or generation, inspect both output files in a local smoke test.

## Commits and Pull Requests

Git history is empty. Use short, imperative commit subjects such as `Preserve author names in translated PDFs`. In pull requests, summarize the behavior change, link relevant issues, and list the checks you ran. Include before-and-after page screenshots for visible layout changes.
