"""Build the Turkish Person 1 academic report DOCX from Markdown.

The generated document uses Times New Roman 12 pt body text and 1.5 line
spacing, embeds every referenced figure and renders Markdown tables, lists,
code blocks and basic inline emphasis.  It reads only local project files and
never downloads anything.

Usage::

    python scripts/build_report_docx.py
    python scripts/build_report_docx.py --input reports/person1_report.md \
        --output reports/person1_report.docx
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph

__all__ = ["build_report_docx", "main"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "reports" / "person1_report.md"
DEFAULT_OUTPUT = REPO_ROOT / "reports" / "person1_report.docx"

BODY_FONT = "Times New Roman"
CODE_FONT = "Consolas"
BODY_SIZE_PT = 12.0
LINE_SPACING = 1.5
BLACK = RGBColor(0x00, 0x00, 0x00)
HEADING_COLOR = RGBColor(0x1F, 0x3A, 0x5F)
MUTED = RGBColor(0x40, 0x40, 0x40)

_INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_IMAGE_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<target>[^)]+)\)\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(?P<text>.+?)\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_BULLET_RE = re.compile(r"^(?P<indent>\s*)[-*]\s+(?P<text>.+?)\s*$")
_ORDERED_RE = re.compile(r"^(?P<indent>\s*)(?P<number>\d+)\.\s+(?P<text>.+?)\s*$")
_TABLE_CAPTION_RE = re.compile(r"^\*\*(?P<text>Tablo\s+[^*]+)\*\*\s*$")


# ---------------------------------------------------------------------------
# Low-level docx formatting helpers
# ---------------------------------------------------------------------------


def _set_rfonts(element: Any, font_name: str) -> None:
    rpr = element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)


def _style_run(
    run: Any,
    *,
    font_name: str = BODY_FONT,
    size_pt: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor | None = None,
) -> None:
    run.font.name = font_name
    _set_rfonts(run._element, font_name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _configure_styles(document: Document) -> None:
    styles = document.styles

    normal = styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE_PT)
    normal.font.color.rgb = BLACK
    _set_rfonts(normal._element, BODY_FONT)
    normal_pf = normal.paragraph_format
    normal_pf.line_spacing = LINE_SPACING
    normal_pf.space_before = Pt(0)
    normal_pf.space_after = Pt(6)

    for style_name, size, is_italic in (
        ("Heading 1", 16.0, False),
        ("Heading 2", 13.5, False),
        ("Heading 3", 12.5, False),
    ):
        style = styles[style_name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = is_italic
        style.font.color.rgb = HEADING_COLOR
        _set_rfonts(style._element, BODY_FONT)
        pf = style.paragraph_format
        pf.line_spacing = LINE_SPACING
        pf.keep_with_next = True
        pf.space_before = Pt(12 if style_name != "Heading 3" else 8)
        pf.space_after = Pt(8 if style_name != "Heading 3" else 4)

    for list_style_name in ("List Bullet", "List Number"):
        if list_style_name in [s.name for s in styles]:
            style = styles[list_style_name]
            style.font.name = BODY_FONT
            style.font.size = Pt(BODY_SIZE_PT)
            _set_rfonts(style._element, BODY_FONT)


def _configure_page(document: Document) -> None:
    section = document.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.footer_distance = Cm(1.25)
    _add_footer(section)


def _add_footer(section: Any) -> None:
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(
        "Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti — Kişi 1 Raporu | Sayfa "
    )
    _style_run(run, size_pt=9.0, color=MUTED)

    field_run = paragraph.add_run()
    _style_run(field_run, size_pt=9.0, color=MUTED)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separator = OxmlElement("w:fldChar")
    separator.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    field_run._r.append(begin)
    field_run._r.append(instruction)
    field_run._r.append(separator)
    field_run._r.append(placeholder)
    field_run._r.append(end)


def _shade(element: Any, fill: str) -> None:
    """Apply solid background shading to a paragraph or table cell properties element."""
    properties = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def _shade_cell(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _add_page_break(document: Document) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run()
    run.add_break(WD_BREAK.PAGE)


def _repeat_table_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


# ---------------------------------------------------------------------------
# Inline Markdown rendering
# ---------------------------------------------------------------------------


def _preprocess_links(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        target = match.group(2).strip()
        if target.startswith("#") or target == label:
            return label
        return f"{label} ({target})"

    return _LINK_RE.sub(_replace, text)


def add_inline_text(
    paragraph: Paragraph,
    text: str,
    *,
    size_pt: float = BODY_SIZE_PT,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
) -> None:
    """Render inline Markdown emphasis/code into a paragraph."""
    cleaned = _preprocess_links(text)
    position = 0
    for match in _INLINE_RE.finditer(cleaned):
        if match.start() > position:
            run = paragraph.add_run(cleaned[position : match.start()])
            _style_run(run, size_pt=size_pt, bold=bold, italic=italic, color=color)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            _style_run(run, size_pt=size_pt, bold=True, italic=italic, color=color)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            _style_run(
                run,
                font_name=CODE_FONT,
                size_pt=max(size_pt - 1.5, 8.0),
                bold=bold,
                italic=False,
                color=color,
            )
        else:
            run = paragraph.add_run(token[1:-1])
            _style_run(run, size_pt=size_pt, bold=bold, italic=True, color=color)
        position = match.end()
    if position < len(cleaned):
        run = paragraph.add_run(cleaned[position:])
        _style_run(run, size_pt=size_pt, bold=bold, italic=italic, color=color)


def _plain_inline(text: str) -> str:
    """Strip inline Markdown markers for simple table cell text."""
    cleaned = _preprocess_links(text)
    cleaned = cleaned.replace("**", "").replace("`", "")
    cleaned = re.sub(r"(?<!\w)\*(?!\s)([^*]+?)\*", r"\1", cleaned)
    return cleaned.replace("<br>", "\n").strip()


# ---------------------------------------------------------------------------
# Block Markdown rendering
# ---------------------------------------------------------------------------


def _add_heading(document: Document, level: int, text: str, *, first: bool) -> None:
    if level == 1:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(6)
        paragraph.paragraph_format.space_after = Pt(14)
        paragraph.paragraph_format.keep_with_next = True
        add_inline_text(paragraph, text, size_pt=17.0, bold=True, color=HEADING_COLOR)
        return
    if level == 2 and not first:
        _add_page_break(document)
    style_name = {2: "Heading 1", 3: "Heading 2", 4: "Heading 3"}[level]
    paragraph = document.add_paragraph(style=style_name)
    add_inline_text(
        paragraph,
        text,
        size_pt={2: 16.0, 3: 13.5, 4: 12.5}[level],
        bold=True,
        color=HEADING_COLOR,
    )


def _add_paragraph(document: Document, lines: Sequence[str]) -> None:
    text = " ".join(line.strip() for line in lines if line.strip())
    if not text:
        return
    caption_match = _TABLE_CAPTION_RE.match(text)
    if caption_match:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_before = Pt(8)
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(caption_match.group("text").strip())
        _style_run(run, size_pt=11.0, bold=True, color=BLACK)
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline_text(paragraph, text)


def _add_list_item(document: Document, text: str, *, marker: str, depth: int) -> None:
    paragraph = document.add_paragraph()
    pf = paragraph.paragraph_format
    left = 0.75 + 0.6 * depth
    pf.left_indent = Cm(left)
    pf.first_line_indent = Cm(-0.45)
    pf.line_spacing = LINE_SPACING
    pf.space_after = Pt(2)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = paragraph.add_run(f"{marker}\t")
    _style_run(run, size_pt=BODY_SIZE_PT)
    add_inline_text(paragraph, text, size_pt=BODY_SIZE_PT)


def _add_quote(document: Document, lines: Sequence[str]) -> None:
    text = " ".join(line.lstrip("> ").strip() for line in lines)
    paragraph = document.add_paragraph()
    pf = paragraph.paragraph_format
    pf.left_indent = Cm(0.8)
    pf.right_indent = Cm(0.8)
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline_text(paragraph, text, size_pt=11.0, italic=True, color=MUTED)


def _add_code_block(document: Document, lines: Sequence[str]) -> None:
    for line in lines:
        paragraph = document.add_paragraph()
        pf = paragraph.paragraph_format
        pf.left_indent = Cm(0.5)
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        _shade(paragraph._p, "F2F4F7")
        run = paragraph.add_run(line if line else " ")
        _style_run(run, font_name=CODE_FONT, size_pt=9.0, color=BLACK)
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _add_table(document: Document, header: list[str], rows: list[list[str]]) -> None:
    column_count = len(header)
    table: Table = document.add_table(rows=1, cols=column_count)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    header_cells = table.rows[0].cells
    for index, cell_text in enumerate(header):
        cell = header_cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(_plain_inline(cell_text))
        _style_run(run, size_pt=9.5, bold=True, color=BLACK)
        _shade_cell(cell, "DCE6F1")
    _repeat_table_header(table.rows[0])

    for row_values in rows:
        cells = table.add_row().cells
        for index in range(column_count):
            value = row_values[index] if index < len(row_values) else ""
            cell = cells[index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            plain_value = _plain_inline(value)
            parts = plain_value.split("\n")
            for part_index, part in enumerate(parts):
                run = paragraph.add_run(part)
                _style_run(run, size_pt=9.5, color=BLACK)
                if part_index < len(parts) - 1:
                    run.add_break()
        # Keep the table slightly separated from following text.
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0


def _add_image(document: Document, alt: str, target: str, base_dir: Path) -> Path:
    image_path = (base_dir / target).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Rapor görseli bulunamadı: {image_path}")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(15.0))
    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(10)
    add_inline_text(caption, alt, size_pt=10.0, italic=True, color=MUTED)
    return image_path


def _is_table_start(lines: Sequence[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    return lines[index].strip().startswith("|") and bool(
        _TABLE_SEPARATOR_RE.match(lines[index + 1])
    )


def _collect_table(lines: Sequence[str], start: int) -> tuple[list[str], list[list[str]], int]:
    header = _split_table_row(lines[start])
    rows: list[list[str]] = []
    index = start + 2
    while index < len(lines) and lines[index].strip().startswith("|"):
        if _TABLE_SEPARATOR_RE.match(lines[index]):
            index += 1
            continue
        rows.append(_split_table_row(lines[index]))
        index += 1
    return header, rows, index


def _collect_paragraph(lines: Sequence[str], start: int) -> tuple[list[str], int]:
    collected: list[str] = []
    index = start
    while index < len(lines):
        current = lines[index]
        stripped = current.strip()
        if not stripped:
            break
        if collected and (
            stripped.startswith("|")
            or stripped.startswith("```")
            or stripped.startswith("#")
            or _IMAGE_RE.match(stripped)
            or _BULLET_RE.match(current)
            or _ORDERED_RE.match(current)
            or stripped.startswith(">")
        ):
            break
        collected.append(current)
        index += 1
    return collected, index


def _collect_list_item_text(lines: Sequence[str], start: int, first_text: str) -> tuple[str, int]:
    """Join an indented continuation block into the same list item paragraph."""
    parts = [first_text.strip()]
    index = start + 1
    while index < len(lines):
        current = lines[index]
        stripped = current.strip()
        if not stripped or not current[:1].isspace():
            break
        if (
            _BULLET_RE.match(current)
            or _ORDERED_RE.match(current)
            or stripped.startswith(("#", "```", ">", "|"))
            or _IMAGE_RE.match(stripped)
        ):
            break
        parts.append(stripped)
        index += 1
    return " ".join(parts), index


def build_report_docx(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Render the Markdown report into a formatted DOCX and return build statistics."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Markdown rapor dosyası bulunamadı: {input_path}")
    markdown = input_path.read_text(encoding="utf-8")
    lines = markdown.splitlines()
    base_dir = input_path.parent

    document = Document()
    _configure_page(document)
    _configure_styles(document)
    document.core_properties.title = (
        "Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti — Kişi 1 Raporu"
    )
    document.core_properties.author = "Kişi 1 — Veri ve Makine Öğrenmesi"
    document.core_properties.subject = "Yazılım Güvenliği dönem projesi: Bölüm 2, 3, 4 ve 8"
    document.core_properties.keywords = (
        "Isolation Forest, CSIC 2010, anomali tespiti, HTTP log analizi, makine öğrenmesi"
    )
    document.core_properties.comments = (
        "reports/person1_report.md dosyasından scripts/build_report_docx.py ile üretilmiştir."
    )

    stats: dict[str, Any] = {
        "headings": 0,
        "paragraphs": 0,
        "list_items": 0,
        "tables": 0,
        "table_rows": 0,
        "images": [],
        "code_blocks": 0,
        "quotes": 0,
    }
    first_heading = True
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped.startswith("```"):
            index += 1
            block: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index].rstrip())
                index += 1
            if index < len(lines):
                index += 1
            _add_code_block(document, block)
            stats["code_blocks"] += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            _add_heading(
                document,
                level,
                heading_match.group("text"),
                first=first_heading,
            )
            first_heading = False
            stats["headings"] += 1
            index += 1
            continue

        image_match = _IMAGE_RE.match(stripped)
        if image_match:
            resolved = _add_image(
                document,
                image_match.group("alt"),
                image_match.group("target"),
                base_dir,
            )
            stats["images"].append(resolved.relative_to(base_dir).as_posix())
            index += 1
            continue

        if _is_table_start(lines, index):
            header, rows, next_index = _collect_table(lines, index)
            _add_table(document, header, rows)
            stats["tables"] += 1
            stats["table_rows"] += len(rows) + 1
            index = next_index
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip())
                index += 1
            _add_quote(document, quote_lines)
            stats["quotes"] += 1
            continue

        bullet_match = _BULLET_RE.match(line)
        if bullet_match:
            depth = len(bullet_match.group("indent")) // 2
            marker = "•" if depth == 0 else "–"
            item_text, next_index = _collect_list_item_text(
                lines, index, bullet_match.group("text")
            )
            _add_list_item(
                document,
                item_text,
                marker=marker,
                depth=depth,
            )
            stats["list_items"] += 1
            index = next_index
            continue

        ordered_match = _ORDERED_RE.match(line)
        if ordered_match:
            depth = len(ordered_match.group("indent")) // 2
            marker = f"{ordered_match.group('number')}."
            item_text, next_index = _collect_list_item_text(
                lines, index, ordered_match.group("text")
            )
            _add_list_item(
                document,
                item_text,
                marker=marker,
                depth=depth,
            )
            stats["list_items"] += 1
            index = next_index
            continue

        paragraph_lines, next_index = _collect_paragraph(lines, index)
        if paragraph_lines:
            _add_paragraph(document, paragraph_lines)
            stats["paragraphs"] += 1
            index = next_index
        else:
            index += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    document.save(str(temporary_path))
    temporary_path.replace(output_path)
    stats["output_path"] = str(output_path.resolve())
    stats["output_bytes"] = int(output_path.stat().st_size)
    return stats


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="Kişi 1 akademik raporunu Markdown'dan biçimli DOCX'e dönüştür"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        stats = build_report_docx(args.input, args.output)
    except Exception as exc:  # noqa: BLE001 - CLI reports a clean Turkish error
        print(f"[HATA] Rapor DOCX üretilemedi: {exc}")
        return 1
    print("Kişi 1 raporu DOCX olarak üretildi.")
    print(f"  Çıktı        : {stats['output_path']} ({stats['output_bytes']:,} bayt)")
    print(f"  Başlık       : {stats['headings']}, paragraf: {stats['paragraphs']}")
    print(
        f"  Tablo        : {stats['tables']} ({stats['table_rows']} satır), "
        f"görsel: {len(stats['images'])}, liste öğesi: {stats['list_items']}"
    )
    print("  Biçim        : Times New Roman 12 pt, 1,5 satır aralığı, A4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
