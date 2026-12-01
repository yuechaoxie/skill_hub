# Upstream Source

- Repository: `https://gitlab.carizon.work/05RMX5O/pdfmathtranslate`
- Pinned commit: `bea35eacdc67a8bfaa6f3cd2ee903c9f03ef46ee`

## Vendored modules

This skill vendors and trims the upstream core pieces that perform:

- page layout detection
- PDF parsing and replacement
- translation through an OpenAI-compatible chat-completions backend
- translated PDF generation
- side-by-side bilingual PDF generation

## Explicitly removed

- `gradio`
- GUI entrypoints
- web backend code
- non OpenAI-compatible translator providers
