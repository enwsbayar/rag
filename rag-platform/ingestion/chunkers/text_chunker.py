"""Metin chunking: recursive character splitting + (markdown ise) header-based bolme.

Kullanim alani: .txt/.md dosyalari, PDF/Word'den cikarilan metin, ve
tanimsiz/bilinmeyen uzantili dosyalar (generic fallback).
"""

import re


def recursive_char_split(text: str, chunk_size: int, overlap: int,
                          separators: list[str] | None = None) -> list[str]:
    """Paragraf -> satir -> cumle -> karakter kademeli bolme + overlap."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    if not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text.strip()]

    sep = separators[0]
    rest_seps = separators[1:]
    pieces = list(text) if sep == "" else text.split(sep)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else current + sep + piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size and rest_seps:
                chunks.extend(recursive_char_split(piece, chunk_size, overlap, rest_seps))
                current = ""
            else:
                current = piece
    if current:
        chunks.append(current)

    if overlap > 0 and len(chunks) > 1:
        merged = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            merged.append(tail + chunks[i])
        chunks = merged

    return [c.strip() for c in chunks if c.strip()]


_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """Markdown'i basliklara gore boler. (baslik_yolu, icerik) listesi doner."""
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    header_stack: list[tuple[int, str]] = []

    if matches[0].start() > 0:
        leading = text[: matches[0].start()].strip()
        if leading:
            sections.append(("", leading))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        header_stack = [h for h in header_stack if h[0] < level]
        header_stack.append((level, title))
        header_path = " > ".join(t for _, t in header_stack)

        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        sections.append((header_path, content))

    return sections


def chunk_text(text: str, chunk_size: int, overlap: int,
               is_markdown: bool = False) -> list[tuple[str, str]]:
    """(baslik/section adi, chunk metni) listesi doner."""
    result: list[tuple[str, str]] = []
    if is_markdown:
        for header_path, content in markdown_sections(text):
            if not content.strip():
                continue
            prefixed = f"{header_path}\n\n{content}" if header_path else content
            for sub_chunk in recursive_char_split(prefixed, chunk_size, overlap):
                result.append((header_path, sub_chunk))
    else:
        for sub_chunk in recursive_char_split(text, chunk_size, overlap):
            result.append(("", sub_chunk))
    return result
