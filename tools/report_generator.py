"""PDF report generator built on ReportLab.

Produces professional-grade PDF documents from Markdown content with:

- Title page (large title, subtitle, author, date)
- Table of Contents (auto-generated from headings)
- Running headers (report title) and footers (page number)
- Markdown-to-PDF conversion (headings, paragraphs, lists, tables,
  code blocks, blockquotes, horizontal rules, inline formatting)
- Chart / image embedding (PNG via ``Image`` flowable)
- Page numbering

Usage:
    >>> from tools.report_generator import PDFReport
    >>> report = PDFReport()
    >>> report.build(
    ...     title="AI Market Analysis",
    ...     subtitle="Q2 2025",
    ...     content=markdown_string,
    ...     charts=[path_to_png],
    ...     output_path="output/report.pdf",
    ... )
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable
from reportlab.platypus.tableofcontents import TableOfContents

from config import ReportSettings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Regex to pick up inline markup inside a paragraph / list item.
_RE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_RE_ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_RE_INLINE_CODE = re.compile(r"`(.+?)`")
_RE_LINK = re.compile(r"\[(.+?)\]\((.+?)\)")
_RE_HEADING = re.compile(r"^(#{1,3})\s+(.+)$")
_RE_ORDERED = re.compile(r"^\d+\.\s+(.*)$")
_RE_UNORDERED = re.compile(r"^[-*+]\s+(.*)$")
_RE_BLOCKQUOTE = re.compile(r"^>\s?(.*)$")
_RE_TABLE_ROW = re.compile(r"^\|(.+)\|$")
_RE_TABLE_SEP = re.compile(r"^\|[-:| ]+\|$")
_RE_CODE_FENCE = re.compile(r"^```(\w*)$")
_RE_HR = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")
_RE_IMAGE = re.compile(r"!\[(.*?)\]\((.+?)\)")


# ---------------------------------------------------------------------------
# Custom flowables
# ---------------------------------------------------------------------------


class CodeBlock(Flowable):
    """A rectangular code block with a light background and monospace font."""

    def __init__(self, code: str, font_size: int = 8, padding: int = 8) -> None:
        super().__init__()
        self.code: str = code.rstrip("\n")
        self.font_size: int = font_size
        self.padding: int = padding
        self._lines: list[str] = self.code.split("\n")
        # Approximate character width for monospace at the given font size.
        self._char_w = self.font_size * 0.6
        self._line_h = self.font_size * 1.35
        self.width = max(len(line) for line in self._lines) * self._char_w + 2 * padding
        self.height = len(self._lines) * self._line_h + 2 * padding

    def draw(self) -> None:
        from reportlab.pdfbase.pdfmetrics import stringWidth
        from reportlab.pdfbase import _fontdata

        canvas = self.canv
        canvas.saveState()
        # Background.
        canvas.setFillColor(colors.Color(0.94, 0.94, 0.94))
        r = 3
        canvas.roundRect(0, 0, self.width, self.height, r, fill=1, stroke=0)
        # Text.
        canvas.setFillColor(colors.Color(0.15, 0.15, 0.15))
        canvas.setFont("Courier", self.font_size)
        for i, line in enumerate(self._lines):
            y = self.height - self.padding - (i + 1) * self._line_h + self._line_h * 0.75
            canvas.drawString(self.padding, y, line)
        canvas.restoreState()


class BlockQuote(Flowable):
    """An indented block with a vertical bar on the left side."""

    def __init__(self, text: str, style: ParagraphStyle) -> None:
        super().__init__()
        self._para = Paragraph(text, style)
        self._para.wrap(0, 0)  # Force internal sizing.
        self._bar_width = 3
        self._indent = 10
        self.width = self._para.width + self._indent + self._bar_width + 6
        self.height = self._para.height

    def draw(self) -> None:
        canvas = self.canv
        canvas.saveState()
        canvas.setStrokeColor(colors.Color(0.6, 0.6, 0.6))
        canvas.setLineWidth(self._bar_width)
        canvas.line(self._bar_width / 2, 0, self._bar_width / 2, self.height)
        canvas.restoreState()
        self._para.drawOn(canvas, self._bar_width + self._indent, 0)


# ---------------------------------------------------------------------------
# Page template
# ---------------------------------------------------------------------------


class _ReportDocTemplate(BaseDocTemplate):
    """Custom doc template that coordinates page templates for the report.

    Two page templates are defined:

    * ``Title`` – no header / footer, centred frame for the title page.
    * ``Normal`` – includes header (report title) and footer (page number).
    """

    def __init__(self, filename: str, report_ref: PDFReport, **kwargs: Any) -> None:
        self._report_ref: PDFReport = report_ref  # Keep back-ref for callbacks.
        super().__init__(filename, **kwargs)

    def afterPage(self) -> None:
        """Called after each page is rendered (used by TOC)."""
        pass


# ---------------------------------------------------------------------------
# Main report class
# ---------------------------------------------------------------------------


class PDFReport:
    """Assemble a professional PDF report from Markdown content.

    Example:
        >>> report = PDFReport()
        >>> report.build(
        ...     title="Research: AI in Healthcare",
        ...     content="# Executive Summary\\n...",
        ...     output_path="output/report.pdf",
        ...     author="Research Employee",
        ... )
    """

    def __init__(self, settings: ReportSettings | None = None) -> None:
        """Configure layout parameters from settings.

        Args:
            settings: Optional pre-loaded report settings.
        """
        self.settings: ReportSettings = settings or ReportSettings()
        self._page_size = A4 if self.settings.page_size.upper() == "A4" else letter
        self._margin_left = self.settings.margin_left * mm
        self._margin_right = self.settings.margin_right * mm
        self._margin_top = self.settings.margin_top * mm
        self._margin_bottom = self.settings.margin_bottom * mm
        self._page_w = self._page_size[0] - self._margin_left - self._margin_right
        self._page_h = self._page_size[1] - self._margin_top - self._margin_bottom
        self._styles: dict[str, ParagraphStyle] = {}
        self._toc: TableOfContents | None = None
        self._report_title: str = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        *,
        title: str,
        content: str,
        output_path: str | Path,
        subtitle: str | None = None,
        author: str | None = None,
        charts: list[str | Path] | None = None,
    ) -> Path:
        """Build the PDF and persist it.

        Args:
            title:       Report title (appears on the title page and header).
            content:     Markdown-formatted body.
            output_path: Destination PDF file path.
            subtitle:    Optional subtitle (appears below the title).
            author:      Optional author name.
            charts:      Optional list of PNG image paths to embed after the
                         body content.

        Returns:
            The absolute path to the generated PDF.
        """
        self._report_title = title
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._build_styles()

        story: list[Flowable] = []

        # 1. Title page ------------------------------------------------
        story.append(NextPageTemplate("Title"))
        story.extend(self._build_title_page(title, subtitle, author))
        story.append(NextPageTemplate("Normal"))
        story.append(PageBreak())

        # 2. Table of Contents -----------------------------------------
        self._toc = TableOfContents()
        self._toc.dotsMinLevel = 0
        self._style_toc()
        story.append(self._toc)
        story.append(PageBreak())

        # 3. Body content ----------------------------------------------
        body_flowables = self._parse_markdown(content)
        story.extend(body_flowables)

        # 4. Charts ----------------------------------------------------
        if charts:
            story.append(Spacer(1, 12 * mm))
            for chart_path in charts:
                img = Image(str(chart_path), width=self.settings.chart_width * 0.75,
                            height=self.settings.chart_height * 0.75)
                story.append(img)
                story.append(Spacer(1, 6 * mm))

        # 5. Build the document ----------------------------------------
        doc = _ReportDocTemplate(
            str(output_path),
            report_ref=self,
            pagesize=self._page_size,
            leftMargin=self._margin_left,
            rightMargin=self._margin_right,
            topMargin=self._margin_top,
            bottomMargin=self._margin_bottom,
            title=title,
            author=author or "AI Research Employee",
        )

        # Set up page templates.
        frame_w = self._page_size[0] - self._margin_left - self._margin_right
        frame_h = self._page_size[1] - self._margin_top - self._margin_bottom

        title_frame = Frame(
            self._margin_left, self._margin_top, frame_w, frame_h,
            id="TitleFrame",
            showBoundary=0,
        )
        normal_frame = Frame(
            self._margin_left, self._margin_top, frame_w, frame_h,
            id="NormalFrame",
            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
            showBoundary=0,
        )

        doc.addPageTemplates([
            PageTemplate(id="Title", frames=[title_frame], onPage=self._draw_title_page_layout),
            PageTemplate(id="Normal", frames=[normal_frame], onPage=self._draw_normal_page_layout),
        ])

        # multiBuild is required for TOC auto-population.
        doc.multiBuild(story)
        logger.info("PDF report generated: %s", output_path.resolve())
        return output_path.resolve()

    # ------------------------------------------------------------------
    # Styles
    # ------------------------------------------------------------------

    def _build_styles(self) -> None:
        """Build custom paragraph styles based on configured font sizes."""
        self._styles = {
            "title": ParagraphStyle(
                "ReportTitle",
                fontName="Helvetica-Bold",
                fontSize=self.settings.title_font_size,
                leading=self.settings.title_font_size * 1.2,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#1e3a5f"),
                spaceAfter=6 * mm,
            ),
            "subtitle": ParagraphStyle(
                "ReportSubtitle",
                fontName="Helvetica",
                fontSize=14,
                leading=18,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#475569"),
                spaceAfter=4 * mm,
            ),
            "author": ParagraphStyle(
                "ReportAuthor",
                fontName="Helvetica-Oblique",
                fontSize=10,
                leading=14,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#64748b"),
                spaceAfter=2 * mm,
            ),
            "date_style": ParagraphStyle(
                "ReportDate",
                fontName="Helvetica",
                fontSize=9,
                leading=13,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#94a3b8"),
            ),
            "heading1": ParagraphStyle(
                "Heading1Custom",
                fontName="Helvetica-Bold",
                fontSize=self.settings.heading1_font_size,
                leading=self.settings.heading1_font_size * 1.3,
                spaceBefore=8 * mm,
                spaceAfter=4 * mm,
                textColor=colors.HexColor("#1e3a5f"),
                borderWidth=0,
                borderPadding=0,
            ),
            "heading2": ParagraphStyle(
                "Heading2Custom",
                fontName="Helvetica-Bold",
                fontSize=self.settings.heading2_font_size,
                leading=self.settings.heading2_font_size * 1.3,
                spaceBefore=6 * mm,
                spaceAfter=3 * mm,
                textColor=colors.HexColor("#334155"),
            ),
            "heading3": ParagraphStyle(
                "Heading3Custom",
                fontName="Helvetica-Bold",
                fontSize=self.settings.heading3_font_size,
                leading=self.settings.heading3_font_size * 1.3,
                spaceBefore=4 * mm,
                spaceAfter=2 * mm,
                textColor=colors.HexColor("#475569"),
            ),
            "body": ParagraphStyle(
                "BodyCustom",
                fontName="Helvetica",
                fontSize=self.settings.body_font_size,
                leading=self.settings.body_font_size * 1.5,
                spaceBefore=1 * mm,
                spaceAfter=2 * mm,
                textColor=colors.HexColor("#1e293b"),
            ),
            "body_bold": ParagraphStyle(
                "BodyBold",
                parent=self._styles.get("body", ParagraphStyle("dummy")),
                fontName="Helvetica-Bold",
            ),
            "list_item": ParagraphStyle(
                "ListItem",
                fontName="Helvetica",
                fontSize=self.settings.body_font_size,
                leading=self.settings.body_font_size * 1.5,
                leftIndent=8 * mm,
                spaceBefore=0.5 * mm,
                spaceAfter=0.5 * mm,
                textColor=colors.HexColor("#1e293b"),
            ),
            "code_block": ParagraphStyle(
                "CodeBlockText",
                fontName="Courier",
                fontSize=self.settings.body_font_size - 1,
                leading=self.settings.body_font_size * 1.4,
                leftIndent=2 * mm,
                textColor=colors.HexColor("#1e293b"),
            ),
            "blockquote": ParagraphStyle(
                "BlockQuote",
                fontName="Helvetica-Oblique",
                fontSize=self.settings.body_font_size,
                leading=self.settings.body_font_size * 1.5,
                leftIndent=10 * mm,
                rightIndent=5 * mm,
                spaceBefore=2 * mm,
                spaceAfter=2 * mm,
                textColor=colors.HexColor("#475569"),
            ),
            "table_header": ParagraphStyle(
                "TableHeader",
                fontName="Helvetica-Bold",
                fontSize=self.settings.body_font_size,
                textColor=colors.white,
                alignment=TA_CENTER,
            ),
            "table_cell": ParagraphStyle(
                "TableCell",
                fontName="Helvetica",
                fontSize=self.settings.body_font_size - 1,
                leading=self.settings.body_font_size * 1.4,
                textColor=colors.HexColor("#1e293b"),
            ),
        }

    def _style_toc(self) -> None:
        """Apply paragraph styles to the Table of Contents entries."""
        if self._toc is None:
            return
        self._toc.levelStyles = [
            ParagraphStyle(
                "TOCHeading1", fontSize=self.settings.heading2_font_size,
                fontName="Helvetica-Bold", leftIndent=0, spaceBefore=3 * mm,
                textColor=colors.HexColor("#1e3a5f"),
            ),
            ParagraphStyle(
                "TOCHeading2", fontSize=self.settings.body_font_size + 1,
                fontName="Helvetica", leftIndent=6 * mm, spaceBefore=1.5 * mm,
                textColor=colors.HexColor("#334155"),
            ),
            ParagraphStyle(
                "TOCHeading3", fontSize=self.settings.body_font_size,
                fontName="Helvetica", leftIndent=12 * mm, spaceBefore=0.5 * mm,
                textColor=colors.HexColor("#475569"),
            ),
        ]

    # ------------------------------------------------------------------
    # Title page
    # ------------------------------------------------------------------

    def _build_title_page(
        self,
        title: str,
        subtitle: str | None,
        author: str | None,
    ) -> list[Flowable]:
        """Return the flowables that make up the title page."""
        items: list[Flowable] = []
        # Vertical spacer to push content toward the vertical centre.
        items.append(Spacer(1, self._page_h * 0.28))

        items.append(Paragraph(self._escape_xml(title), self._styles["title"]))
        if subtitle:
            items.append(Paragraph(self._escape_xml(subtitle), self._styles["subtitle"]))
        items.append(Spacer(1, 8 * mm))
        if author:
            items.append(Paragraph(f"Author: {self._escape_xml(author)}", self._styles["author"]))
        items.append(Spacer(1, 18 * mm))

        # Horizontal rule.
        items.append(HRFlowable(width="60%", thickness=1, color=colors.HexColor("#cbd5e1")))
        items.append(Spacer(1, 4 * mm))

        items.append(
            Paragraph(
                f"Generated: {datetime.now().strftime('%B %d, %Y')}",
                self._styles["date_style"],
            )
        )

        items.append(Spacer(1, 2 * mm))

        # Footer note on the title page.
        items.append(
            Paragraph(
                "AI Research Employee  &bull;  Confidential",
                ParagraphStyle("TitleFooter", parent=self._styles["date_style"], fontSize=8),
            )
        )
        return items

    # ------------------------------------------------------------------
    # Page layout callbacks
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_title_page_layout(canvas: Any, doc: _ReportDocTemplate) -> None:
        """Draw minimal decoration on the title page (light accent bar at top)."""
        canvas.saveState()
        w, h = doc.pagesize
        # Thin accent bar on the title page.
        canvas.setFillColor(colors.HexColor("#1e3a5f"))
        canvas.rect(0, h - 6, w, 6, fill=1, stroke=0)
        # Bottom accent line.
        canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
        canvas.setLineWidth(0.5)
        canvas.line(0, 30, w, 30)
        canvas.restoreState()

    def _draw_normal_page_layout(self, canvas: Any, doc: _ReportDocTemplate) -> None:
        """Draw header and footer on every normal (non-title) page."""
        canvas.saveState()
        w = doc.pagesize[0]

        # --- Header --------------------------------------------------------
        canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
        canvas.setLineWidth(0.8)
        canvas.line(self._margin_left, doc.pagesize[1] - 14,
                     w - self._margin_right, doc.pagesize[1] - 14)

        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(
            self._margin_left,
            doc.pagesize[1] - 12,
            self._report_title[:80],
        )

        # --- Footer --------------------------------------------------------
        canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
        canvas.setLineWidth(0.8)
        canvas.line(self._margin_left, 22, w - self._margin_right, 22)

        page_num = doc.page
        canvas.setFillColor(colors.HexColor("#94a3b8"))
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(
            w - self._margin_right,
            8,
            f"Page {page_num}",
        )
        canvas.drawString(
            self._margin_left,
            8,
            "AI Research Employee",
        )
        canvas.restoreState()

    # ------------------------------------------------------------------
    # Markdown parser
    # ------------------------------------------------------------------

    def _parse_markdown(self, text: str) -> list[Flowable]:
        """Convert Markdown text into a list of ReportLab flowables.

        Args:
            text: Raw Markdown string.

        Returns:
            A list of flowables (Paragraph, Table, CodeBlock, etc.).
        """
        lines = text.split("\n")
        flowables: list[Flowable] = []
        i = 0
        n = len(lines)

        in_code = False
        code_lines: list[str] = []

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # --- Code fence -----------------------------------------------
            code_match = _RE_CODE_FENCE.match(stripped)
            if code_match:
                if not in_code:
                    in_code = True
                    code_lines = []
                    i += 1
                    continue
                flowables.append(CodeBlock("\n".join(code_lines)))
                in_code = False
                i += 1
                continue

            if in_code:
                code_lines.append(line.rstrip())
                i += 1
                continue

            # --- Empty line -----------------------------------------------
            if not stripped:
                i += 1
                continue

            # --- Heading --------------------------------------------------
            m = _RE_HEADING.match(stripped)
            if m:
                level = len(m.group(1))
                text_content = self._inline_to_xml(m.group(2))
                style_key = f"heading{level}"
                flowables.append(Paragraph(text_content, self._styles.get(style_key, self._styles["body"])))
                i += 1
                continue

            # --- Horizontal rule ------------------------------------------
            if _RE_HR.match(stripped):
                flowables.append(HRFlowable(width="100%", thickness=1,
                                            color=colors.HexColor("#cbd5e1"),
                                            spaceBefore=4 * mm, spaceAfter=4 * mm))
                i += 1
                continue

            # --- Blockquote -----------------------------------------------
            if _RE_BLOCKQUOTE.match(stripped):
                quote_lines: list[str] = []
                while i < n:
                    qm = _RE_BLOCKQUOTE.match(lines[i].strip())
                    if not qm:
                        break
                    quote_lines.append(qm.group(1))
                    i += 1
                text_content = self._inline_to_xml(" ".join(quote_lines))
                flowables.append(BlockQuote(text_content, self._styles["blockquote"]))
                continue

            # --- Table ----------------------------------------------------
            if _RE_TABLE_ROW.match(stripped):
                table_data: list[list[Paragraph]] = []
                header_cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                header_row = [
                    Paragraph(self._inline_to_xml(c), self._styles["table_header"])
                    for c in header_cells
                ]
                table_data.append(header_row)
                i += 1

                if i < n and _RE_TABLE_SEP.match(lines[i].strip()):
                    i += 1

                while i < n and _RE_TABLE_ROW.match(lines[i].strip()):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    data_row = [
                        Paragraph(self._inline_to_xml(c), self._styles["table_cell"])
                        for c in cells
                    ]
                    table_data.append(data_row)
                    i += 1

                if table_data:
                    tbl = Table(table_data, hAlign="LEFT", repeatRows=1)
                    tbl.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), self.settings.body_font_size - 1),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                        ("TOPPADDING", (0, 0), (-1, 0), 6),
                        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
                        ("TOPPADDING", (0, 1), (-1, -1), 4),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.Color(0.97, 0.97, 0.97)]),
                    ]))
                    flowables.append(tbl)
                continue

            # --- Image ----------------------------------------------------
            m_img = _RE_IMAGE.match(stripped)
            if m_img:
                img_path = m_img.group(2)
                if Path(img_path).exists():
                    img = Image(img_path, width=self.settings.chart_width * 0.75,
                                height=self.settings.chart_height * 0.75)
                    flowables.append(img)
                else:
                    logger.warning("Image not found: %s", img_path)
                i += 1
                continue

            # --- Ordered list --------------------------------------------
            if _RE_ORDERED.match(stripped):
                list_idx = 1
                while i < n and _RE_ORDERED.match(lines[i].strip()):
                    text_content = self._inline_to_xml(_RE_ORDERED.match(lines[i].strip()).group(1))
                    flowables.append(
                        Paragraph(f"<b>{list_idx}.</b>&nbsp;&nbsp;{text_content}",
                                  self._styles["list_item"])
                    )
                    list_idx += 1
                    i += 1
                continue

            # --- Unordered list ------------------------------------------
            if _RE_UNORDERED.match(stripped):
                while i < n and _RE_UNORDERED.match(lines[i].strip()):
                    text_content = self._inline_to_xml(_RE_UNORDERED.match(lines[i].strip()).group(1))
                    flowables.append(
                        Paragraph(f"&bull;&nbsp;&nbsp;{text_content}",
                                  self._styles["list_item"])
                    )
                    i += 1
                continue

            # --- Paragraph (default) --------------------------------------
            para_lines: list[str] = []
            while i < n:
                cl = lines[i].strip()
                if not cl:
                    i += 1
                    break
                if (_RE_HEADING.match(cl) or _RE_HR.match(cl) or
                    _RE_TABLE_ROW.match(cl) or _RE_CODE_FENCE.match(cl) or
                    _RE_BLOCKQUOTE.match(cl) or _RE_ORDERED.match(cl) or
                    _RE_UNORDERED.match(cl) or _RE_IMAGE.match(cl)):
                    break
                para_lines.append(cl)
                i += 1

            if para_lines:
                text_content = self._inline_to_xml(" ".join(para_lines))
                flowables.append(Paragraph(text_content, self._styles["body"]))

        return flowables

    # ------------------------------------------------------------------
    # Inline markup helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _inline_to_xml(text: str) -> str:
        """Convert Markdown inline markup to ReportLab XML tags.

        Transformations applied (in order):
            ``**bold**`` → ``<b>bold</b>``
            ``*italic*`` → ``<i>italic</i>``
            ``[text](url)`` → ``<a href="url">text</a>``
            ```code``` → ``<font face=\"Courier\">code</font>``

        Args:
            text: Raw inline Markdown text.

        Returns:
            XML-safe string for ReportLab ``Paragraph``.
        """
        # Escape XML special characters first.
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        # Apply markup (order matters: bold before italic to handle ** correctly).
        text = _RE_BOLD.sub(r"<b>\1</b>", text)
        text = _RE_ITALIC.sub(r"<i>\1</i>", text)
        text = _RE_INLINE_CODE.sub(r'<font face="Courier">\1</font>', text)
        text = _RE_LINK.sub(r'<a href="\2" color="#2563eb">\1</a>', text)
        return text

    @staticmethod
    def _escape_xml(text: str) -> str:
        """Escape XML special characters only (no markup conversion)."""
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
