# SPDX-License-Identifier: Apache-2.0
"""Clean-room Pillar B document ingestion subpackage."""

from .asr import LiveAsrDocumentBuilder
from .docx import ingest_docx
from .firewall import (
    ALLOWED_BACKENDS,
    PROHIBITED_BACKENDS,
    LicensePolicyError,
    assert_backend_allowed,
    audit_imported_modules,
    normalize_backend_name,
)
from .markup import (
    detect_block_language,
    ingest_html,
    ingest_markdown,
    ingest_txt,
    link_bilingual_blocks,
)
from .pdf import (
    DoclingDomBBox,
    DoclingDomDocument,
    DoclingDomNode,
    DoclingDomTableCell,
    ingest_docling_dom,
    ingest_pdf,
    ingest_pdf_pypdf,
)
from .pii import PUBLIC_HK_HOTLINES, attach_pii_index, index_pii_spans

__all__ = [
    "ALLOWED_BACKENDS",
    "DoclingDomBBox",
    "DoclingDomDocument",
    "DoclingDomNode",
    "DoclingDomTableCell",
    "LicensePolicyError",
    "LiveAsrDocumentBuilder",
    "PROHIBITED_BACKENDS",
    "PUBLIC_HK_HOTLINES",
    "assert_backend_allowed",
    "attach_pii_index",
    "audit_imported_modules",
    "detect_block_language",
    "index_pii_spans",
    "ingest_docling_dom",
    "ingest_docx",
    "ingest_html",
    "ingest_markdown",
    "ingest_pdf",
    "ingest_pdf_pypdf",
    "ingest_txt",
    "link_bilingual_blocks",
    "normalize_backend_name",
]
