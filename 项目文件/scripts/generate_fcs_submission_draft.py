#!/usr/bin/env python3
"""
Build FCS-style submission draft from the official Word template + thesis DOCX.
Uses python-docx (no separate 'docx skill' in Cursor — this script is the workflow).

Usage (from project root):
  source venv_mac/bin/activate
  python scripts/generate_fcs_submission_draft.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "fcs_templates" / "FCS_MS_Word_Template_2025.docx"
THESIS = ROOT / "SWE2209551_Zhang Zhuoyi_Thesis.docx"
OUT = ROOT / "FCS_Submission_Draft_ZhangZhuoyi.docx"


def strip_body_keep_sectpr(doc: Document) -> None:
    body = doc.element.body
    for child in list(body):
        if child.tag.endswith("p"):
            body.remove(child)


def add_paragraph(doc: Document, text: str, style: str | None = None):
    if style:
        return doc.add_paragraph(text, style=style)
    return doc.add_paragraph(text)


def extract_range(paras, start: int, end: int) -> list[tuple[str, str]]:
    """Return list of (style_name, text) for paragraphs in [start, end)."""
    out = []
    for i in range(start, min(end, len(paras))):
        p = paras[i]
        t = (p.text or "").strip()
        st = p.style.name if p.style else "Normal"
        if not t:
            continue
        # Skip thesis boilerplate headings inside chapters if needed
        skip = {"CHAPTER 1", "CHAPTER 2", "CHAPTER 3", "CHAPTER 4", "CHAPTER 5", "CHAPTER 6"}
        if t in skip:
            continue
        if t in {"BACKGROUND", "LITERATURE REVIEW", "METHODOLOGY", "IMPLEMENTATION"}:
            continue
        out.append((st, t))
    return out


def thesis_chapter_body(paras, chap_start: int, next_chap_start: int) -> list[tuple[str, str]]:
    """Skip first two Heading 1 lines (CHAPTER + title) at chapter start."""
    i = chap_start
    skipped = 0
    while i < next_chap_start and skipped < 2:
        p = paras[i]
        t = (p.text or "").strip()
        st = p.style.name if p.style else "Normal"
        if st == "Heading 1" and t:
            i += 1
            skipped += 1
            continue
        if not t:
            i += 1
            continue
        break
    return extract_range(paras, i, next_chap_start)


def map_to_fcs_body(doc: Document, items: list[tuple[str, str]], prefer_heading1_for_thesis_h1: bool = True):
    for st, t in items:
        if prefer_heading1_for_thesis_h1 and st == "Heading 1":
            add_paragraph(doc, t, style="Heading 1")
        elif st.startswith("Heading"):
            add_paragraph(doc, t, style="Heading 1")
        else:
            add_paragraph(doc, t, style="Body Text")


def main() -> int:
    if not TEMPLATE.exists():
        print("Missing template:", TEMPLATE, file=sys.stderr)
        return 1
    if not THESIS.exists():
        print("Missing thesis:", THESIS, file=sys.stderr)
        return 1

    thesis = Document(str(THESIS))
    paras = thesis.paragraphs

    # Indices (from structure scan of this thesis)
    idx_abstract = 123
    idx_toc = 142
    idx_ch1 = 292
    idx_ch2 = 329
    idx_ch3 = 399
    idx_ch4 = 475
    idx_ch5 = 548
    idx_ch6 = 633
    idx_ref = 695

    abstract_lines = extract_range(paras, idx_abstract + 1, idx_toc)
    abstract_text = " ".join(t for _, t in abstract_lines)
    abstract_text = re.sub(r"\s+", " ", abstract_text).strip()
    words = abstract_text.split()
    if len(words) > 300:
        abstract_text = " ".join(words[:300]) + " ..."

    b1 = thesis_chapter_body(paras, idx_ch1, idx_ch2)
    b2 = thesis_chapter_body(paras, idx_ch2, idx_ch3)
    b3 = thesis_chapter_body(paras, idx_ch3, idx_ch4)
    b4 = thesis_chapter_body(paras, idx_ch4, idx_ch5)
    b5 = thesis_chapter_body(paras, idx_ch5, idx_ch6)
    b6 = thesis_chapter_body(paras, idx_ch6, idx_ref)

    doc = Document(str(TEMPLATE))
    strip_body_keep_sectpr(doc)

    # --- Front matter (FCS sample layout: Normal + List Paragraph + Body Text) ---
    add_paragraph(
        doc,
        "Time-Aware Irregular Encoding and Spatial Graph Priors for Multi-Bin "
        "Fill-Level Forecasting in Smart Waste IoT",
        style="Normal",
    )
    add_paragraph(doc, "")
    add_paragraph(doc, "Zhang ZHUOYI1,*", style="Normal")
    add_paragraph(
        doc,
        "School of Computing and Data Science, Xiamen University Malaysia, Sepang, Malaysia",
        style="List Paragraph",
    )
    add_paragraph(doc, "")
    add_paragraph(
        doc,
        "Received month dd, yyyy; accepted month dd, yyyy",
        style="Body Text",
    )
    add_paragraph(
        doc,
        "E-mail: (corresponding author email). * Corresponding author.",
        style="Body Text",
    )
    add_paragraph(doc, "")
    add_paragraph(
        doc,
        "Note: This file was auto-assembled from the FCS Word template and the degree thesis; "
        "replace placeholders (dates, email) and shorten sections per journal limits.",
        style="Body Text",
    )
    add_paragraph(doc, "")
    add_paragraph(doc, "Abstract", style="Normal")
    add_paragraph(doc, abstract_text, style="Body Text")
    add_paragraph(doc, "")
    add_paragraph(doc, "Key words", style="Heading 1")
    add_paragraph(
        doc,
        "smart waste management; fill level prediction; irregular time series; "
        "LSTM; graph neural networks; IoT sensors",
        style="Body Text",
    )
    add_paragraph(doc, "")

    # --- Main sections (journal numbering) ---
    add_paragraph(doc, "1 Introduction", style="Heading 1")
    map_to_fcs_body(doc, b1, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(doc, "2 Related work", style="Heading 1")
    map_to_fcs_body(doc, b2, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(doc, "3 Method", style="Heading 1")
    map_to_fcs_body(doc, b3, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(doc, "4 Implementation details", style="Heading 1")
    map_to_fcs_body(doc, b4, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(doc, "5 Experiments and results", style="Heading 1")
    map_to_fcs_body(doc, b5, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(doc, "6 Conclusion", style="Heading 1")
    map_to_fcs_body(doc, b6, prefer_heading1_for_thesis_h1=True)
    add_paragraph(doc, "")

    add_paragraph(
        doc,
        "References — to be completed and formatted strictly according to FCS author guidelines.",
        style="Body Text",
    )

    doc.save(str(OUT))
    print("Wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
