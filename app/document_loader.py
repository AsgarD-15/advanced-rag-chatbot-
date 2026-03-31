"""Load documents from PDF, TXT, Markdown, and DOCX formats.

Each loader returns a list of :class:`Document` objects that carry the raw
text together with metadata (source filename, page number, etc.).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional


@dataclass
class Document:
    """A loaded document page / section."""

    text: str
    metadata: Dict[str, object] = field(default_factory=dict)


# ------------------------------------------------------------------
# Format-specific loaders
# ------------------------------------------------------------------

def load_pdf(source: str | BinaryIO, filename: str = "upload.pdf") -> List[Document]:
    """Extract text from a PDF file using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    if isinstance(source, (str, Path)):
        doc = fitz.open(str(source))
    else:
        data = source.read()
        doc = fitz.open(stream=data, filetype="pdf")

    documents: List[Document] = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            documents.append(
                Document(
                    text=text,
                    metadata={"source": filename, "page": page_num, "format": "pdf"},
                )
            )
    doc.close()
    return documents


def load_text(source: str | BinaryIO, filename: str = "upload.txt") -> List[Document]:
    """Load a plain-text or Markdown file."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8")
    else:
        text = source.read().decode("utf-8")

    ext = os.path.splitext(filename)[1].lower()
    fmt = "markdown" if ext == ".md" else "text"
    return [Document(text=text, metadata={"source": filename, "format": fmt})]


def load_docx(source: str | BinaryIO, filename: str = "upload.docx") -> List[Document]:
    """Load a DOCX file using python-docx."""
    from docx import Document as DocxDocument

    if isinstance(source, (str, Path)):
        doc = DocxDocument(str(source))
    else:
        doc = DocxDocument(source)

    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    return [Document(text=text, metadata={"source": filename, "format": "docx"})]


# ------------------------------------------------------------------
# Unified loader
# ------------------------------------------------------------------

_LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_text,
    ".markdown": load_text,
    ".docx": load_docx,
}

SUPPORTED_EXTENSIONS = set(_LOADERS.keys())


def load_document(
    source: str | BinaryIO,
    filename: Optional[str] = None,
) -> List[Document]:
    """Auto-detect format and load a document.

    Parameters
    ----------
    source:
        A file path (str) or file-like binary stream.
    filename:
        Original filename -- used to detect the format when *source* is a
        stream.  When *source* is a path, the filename is derived from it.

    Returns
    -------
    List of :class:`Document` objects.

    Raises
    ------
    ValueError
        If the file format is not supported.
    """
    if isinstance(source, (str, Path)):
        filename = filename or os.path.basename(str(source))

    if filename is None:
        raise ValueError("filename is required when source is a stream")

    ext = os.path.splitext(filename)[1].lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return loader(source, filename=filename)
