"""Sentence-aware chunks that never cross source page boundaries."""

import re
from dataclasses import dataclass

from src.etl.parsers import DocumentPage

_STOPWORDS = {"a", "an", "and", "are", "as", "at", "by", "for", "in", "is", "of", "on", "or", "the", "to", "with"}


@dataclass(frozen=True)
class Chunk:
    source_file: str
    page_number: int
    chunk_index: int
    text: str
    document_type: str
    department: str
    access_tier: int


def _units(text: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n+", text.strip())
    units: list[str] = []
    for sentence in sentences:
        sentence = re.sub(r"\s+", " ", sentence).strip()
        while len(sentence) > max_chars:
            split_at = sentence.rfind(" ", 0, max_chars + 1)
            split_at = split_at if split_at > max_chars // 2 else max_chars
            units.append(sentence[:split_at].strip())
            sentence = sentence[split_at:].strip()
        if sentence:
            units.append(sentence)
    return units


def _topic_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2 and word not in _STOPWORDS}


def _topic_shift(current: str, next_unit: str) -> bool:
    previous = _topic_words(current)
    incoming = _topic_words(next_unit)
    if not previous or not incoming:
        return False
    return len(previous & incoming) / len(previous | incoming) < 0.12


def chunk_page(page: DocumentPage, max_chars: int = 800) -> list[Chunk]:
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    texts: list[str] = []
    current = ""
    for unit in _units(page.text, max_chars):
        size_limit = len(current) + len(unit) + 1 > max_chars
        semantic_boundary = len(current) >= max_chars // 4 and _topic_shift(current, unit)
        if current and (size_limit or semantic_boundary):
            texts.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        texts.append(current)
    return [
        Chunk(page.source_file, page.page_number, i, text, page.document_type, page.department, page.access_tier)
        for i, text in enumerate(texts)
    ]
