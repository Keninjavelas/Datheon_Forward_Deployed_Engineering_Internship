"""Page-aware PDF, CSV row, and Markdown section extraction."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    source_file: str
    page_number: int
    text: str
    document_type: str
    department: str
    access_tier: int


def parse_file(path: Path, source_file: str, department: str, access_tier: int) -> list[DocumentPage]:
    path = Path(path)
    if not department.strip() or not 1 <= access_tier <= 4:
        raise ValueError("department and access_tier (1..4) are required")
    extension = path.suffix.lower()
    if extension == ".pdf":
        with pymupdf.open(path) as document:
            pages = []
            for i, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(DocumentPage(source_file, i, text, "pdf", department, access_tier))
            return pages
    if extension == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return [
                DocumentPage(
                    source_file,
                    i,
                    "; ".join(f"{key}: {value}" for key, value in row.items() if key and value),
                    "csv",
                    department,
                    access_tier,
                )
                for i, row in enumerate(reader, start=1)
                if any(value for value in row.values())
            ]
    if extension in {".md", ".markdown"}:
        text = path.read_text(encoding="utf-8")
        sections = re.split(r"(?=^#{1,6}\s)", text, flags=re.MULTILINE)
        sections = [section.strip() for section in sections if section.strip()]
        return [
            DocumentPage(source_file, i, section, "markdown", department, access_tier)
            for i, section in enumerate(sections, start=1)
        ]
    raise ValueError(f"Unsupported document format: {extension}")
