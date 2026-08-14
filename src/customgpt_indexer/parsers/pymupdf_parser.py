"""PyMuPDF reference parser. Exercises the DocumentParser Protocol."""
from __future__ import annotations

from customgpt_indexer.parsers.protocol import (
    ParseResult,
    register_parser,
)


class PyMuPDFParser:
    name = "pymupdf"
    accepts_mimetypes = ("application/pdf",)

    @property
    def parser_version(self) -> str:
        try:
            import pymupdf
            return f"pymupdf-{pymupdf.__version__}"
        except Exception:
            return "pymupdf-unknown"

    def parse(self, *, payload: bytes, filename: str | None = None) -> ParseResult:
        import io

        import pymupdf

        with pymupdf.open(stream=io.BytesIO(payload), filetype="pdf") as doc:
            pages: list[str] = []
            warnings: list[str] = []
            has_tables = False
            has_figures = False
            # Stage 0 lint fix: the enumerate index was never used (B007).
            # Kept as `_i` rather than dropping `enumerate` so the iteration
            # protocol over the pymupdf Document is byte-for-byte unchanged.
            for _i, page in enumerate(doc):
                pages.append(page.get_text("text"))
                # PyMuPDF table detection (rough — bounding-box heuristic)
                try:
                    tables = page.find_tables()
                    if tables and len(tables.tables) > 0:
                        has_tables = True
                except Exception:
                    pass
                if page.get_images():
                    has_figures = True

            full_text = "\n\n".join(pages)
            page_count = doc.page_count
            word_count = len(full_text.split())
            return ParseResult(
                full_text=full_text,
                structured={"pages": pages},
                page_count=page_count,
                word_count=word_count,
                has_tables=has_tables,
                has_figures=has_figures,
                has_code=False,  # PyMuPDF can't reliably detect code blocks
                has_math=False,  # nor math
                extraction_warnings=warnings,
                extraction_confidence=1.0,
                parser_name=self.name,
                parser_version=self.parser_version,
            )


# Register on module import.
register_parser(PyMuPDFParser())
