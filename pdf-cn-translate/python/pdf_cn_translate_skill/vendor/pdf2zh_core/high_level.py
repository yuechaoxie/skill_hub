"""Trimmed high-level translation helpers vendored from pdfmathtranslate."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
from pathlib import Path
from string import Template
from typing import Any, BinaryIO, Callable

import numpy as np
import tqdm
from babeldoc.assets.assets import get_font_and_metadata
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfinterp import PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pymupdf import Document, Font, Rect

from .converter import TranslateConverter
from .doclayout import OnnxModel
from .pdfinterp import PDFPageInterpreterEx

NOTO_NAME = "noto"

logger = logging.getLogger(__name__)

noto_list = [
    "am",
    "ar",
    "bn",
    "bg",
    "chr",
    "el",
    "gu",
    "iw",
    "hi",
    "kn",
    "ml",
    "mr",
    "ru",
    "sr",
    "ta",
    "te",
    "th",
    "ur",
    "uk",
]


def translate_patch(
    inf: BinaryIO,
    pages: list[int] | None = None,
    vfont: str = "",
    vchar: str = "",
    thread: int = 0,
    doc_zh: Document | None = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    noto_name: str = "",
    noto: Font | None = None,
    callback: object = None,
    cancellation_event: asyncio.Event | None = None,
    model: OnnxModel | None = None,
    envs: dict | None = None,
    prompt: Template | None = None,
    ignore_cache: bool = False,
    batch_translate: Callable[[list[str]], list[str]] | None = None,
    **_: Any,
) -> dict:
    rsrcmgr = PDFResourceManager()
    layout = {}
    device = TranslateConverter(
        rsrcmgr,
        vfont,
        vchar,
        thread,
        layout,
        lang_in,
        lang_out,
        service,
        noto_name,
        noto,
        envs,
        prompt,
        ignore_cache,
        batch_translate=batch_translate,
    )
    obj_patch = {}
    interpreter = PDFPageInterpreterEx(rsrcmgr, device, obj_patch)
    total_pages = len(pages) if pages else doc_zh.page_count

    parser = PDFParser(inf)
    doc = PDFDocument(parser)
    with tqdm.tqdm(total=total_pages) as progress:
        for pageno, page in enumerate(PDFPage.create_pages(doc)):
            if cancellation_event and cancellation_event.is_set():
                raise asyncio.CancelledError("task cancelled")
            if pages and pageno not in pages:
                continue
            progress.update()
            if callback:
                callback(progress)
            page.pageno = pageno
            pix = doc_zh[page.pageno].get_pixmap()
            image = np.frombuffer(pix.samples, np.uint8).reshape(
                pix.height, pix.width, 3
            )[:, :, ::-1]
            page_layout = model.predict(image, imgsz=int(pix.height / 32) * 32)[0]
            box = np.ones((pix.height, pix.width))
            h, w = box.shape
            masked = ["abandon", "figure", "table", "isolate_formula", "formula_caption"]
            for i, detection in enumerate(page_layout.boxes):
                if page_layout.names[int(detection.cls)] not in masked:
                    x0, y0, x1, y1 = detection.xyxy.squeeze()
                    x0, y0, x1, y1 = (
                        np.clip(int(x0 - 1), 0, w - 1),
                        np.clip(int(h - y1 - 1), 0, h - 1),
                        np.clip(int(x1 + 1), 0, w - 1),
                        np.clip(int(h - y0 + 1), 0, h - 1),
                    )
                    box[y0:y1, x0:x1] = i + 2
            for detection in page_layout.boxes:
                if page_layout.names[int(detection.cls)] in masked:
                    x0, y0, x1, y1 = detection.xyxy.squeeze()
                    x0, y0, x1, y1 = (
                        np.clip(int(x0 - 1), 0, w - 1),
                        np.clip(int(h - y1 - 1), 0, h - 1),
                        np.clip(int(x1 + 1), 0, w - 1),
                        np.clip(int(h - y0 + 1), 0, h - 1),
                    )
                    box[y0:y1, x0:x1] = 0
            layout[page.pageno] = box
            page.page_xref = doc_zh.get_new_xref()
            doc_zh.update_object(page.page_xref, "<<>>")
            doc_zh.update_stream(page.page_xref, b"")
            doc_zh[page.pageno].set_contents(page.page_xref)
            interpreter.process_page(page)

    device.close()
    return obj_patch


def translate_stream(
    stream: bytes,
    pages: list[int] | None = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    thread: int = 0,
    vfont: str = "",
    vchar: str = "",
    dual_layout: str = "interleaved",
    callback: object = None,
    cancellation_event: asyncio.Event | None = None,
    model: OnnxModel | None = None,
    envs: dict | None = None,
    prompt: Template | None = None,
    skip_subset_fonts: bool = False,
    ignore_cache: bool = False,
    **kwargs: Any,
) -> tuple[bytes, bytes]:
    font_list = [("tiro", None)]
    font_path = download_remote_fonts(lang_out.lower())
    noto_name = NOTO_NAME
    noto = Font(noto_name, font_path)
    font_list.append((noto_name, font_path))

    doc_en = Document(stream=stream)
    buffer = io.BytesIO()
    doc_en.save(buffer)
    doc_zh = Document(stream=buffer)

    font_id = {}
    for page in doc_zh:
        for font in font_list:
            font_id[font[0]] = page.insert_font(font[0], font[1])

    xreflen = doc_zh.xref_length()
    for xref in range(1, xreflen):
        for label in ["Resources/", ""]:
            try:
                font_res = doc_zh.xref_get_key(xref, f"{label}Font")
                target_key_prefix = f"{label}Font/"
                if font_res[0] == "xref":
                    resource_xref_id = re.search(r"(\d+) 0 R", font_res[1]).group(1)
                    xref = int(resource_xref_id)
                    font_res = ("dict", doc_zh.xref_object(xref))
                    target_key_prefix = ""
                if font_res[0] == "dict":
                    for font in font_list:
                        target_key = f"{target_key_prefix}{font[0]}"
                        font_exist = doc_zh.xref_get_key(xref, target_key)
                        if font_exist[0] == "null":
                            doc_zh.xref_set_key(
                                xref,
                                target_key,
                                f"{font_id[font[0]]} 0 R",
                            )
            except Exception:
                pass

    translated_buffer = io.BytesIO()
    doc_zh.save(translated_buffer)
    obj_patch = translate_patch(translated_buffer, **locals(), **kwargs)

    for obj_id, ops_new in obj_patch.items():
        doc_zh.update_stream(obj_id, ops_new.encode())

    dual_doc = build_dual_document(doc_en, doc_zh, dual_layout=dual_layout)
    if not skip_subset_fonts:
        doc_zh.subset_fonts(fallback=True)
        dual_doc.subset_fonts(fallback=True)
    return (
        doc_zh.write(deflate=True, garbage=3, use_objstms=1),
        dual_doc.write(deflate=True, garbage=3, use_objstms=1),
    )


def validate_dual_layout(dual_layout: str) -> str:
    valid_layouts = {"interleaved", "side-by-side"}
    if dual_layout not in valid_layouts:
        raise ValueError(
            "Unsupported dual layout. Expected one of: interleaved, side-by-side."
        )
    return dual_layout


def build_dual_document(
    source_doc: Document,
    translated_doc: Document,
    dual_layout: str = "interleaved",
) -> Document:
    dual_layout = validate_dual_layout(dual_layout)
    if source_doc.page_count != translated_doc.page_count:
        raise ValueError("Dual PDF requires the source and translated PDFs to align.")

    if dual_layout == "interleaved":
        dual_doc = Document(stream=source_doc.write())
        dual_doc.insert_file(translated_doc)
        page_count = source_doc.page_count
        for page_index in range(page_count):
            dual_doc.move_page(page_count + page_index, page_index * 2 + 1)
        return dual_doc

    dual_doc = Document()
    for page_index in range(source_doc.page_count):
        source_page = source_doc[page_index]
        translated_page = translated_doc[page_index]
        dual_page = dual_doc.new_page(
            width=source_page.rect.width + translated_page.rect.width,
            height=max(source_page.rect.height, translated_page.rect.height),
        )
        dual_page.show_pdf_page(
            Rect(0, 0, source_page.rect.width, source_page.rect.height),
            source_doc,
            page_index,
        )
        dual_page.show_pdf_page(
            Rect(
                source_page.rect.width,
                0,
                source_page.rect.width + translated_page.rect.width,
                translated_page.rect.height,
            ),
            translated_doc,
            page_index,
        )
    return dual_doc


def download_remote_fonts(lang: str) -> str:
    lang = lang.lower()
    lang_name_map = {
        **{la: "GoNotoKurrent-Regular.ttf" for la in noto_list},
        **{
            la: f"SourceHanSerif{region}-Regular.ttf"
            for region, langs in {
                "CN": ["zh-cn", "zh-hans", "zh"],
                "TW": ["zh-tw", "zh-hant"],
                "JP": ["ja"],
                "KR": ["ko"],
            }.items()
            for la in langs
        },
    }
    font_name = lang_name_map.get(lang, "GoNotoKurrent-Regular.ttf")
    configured = os.getenv("NOTO_FONT_PATH")
    if configured and Path(configured).exists():
        logger.info("use font: %s", configured)
        return configured

    font_path, _ = get_font_and_metadata(font_name)
    logger.info("use font: %s", font_path)
    return font_path.as_posix()
