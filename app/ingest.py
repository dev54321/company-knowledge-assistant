from __future__ import annotations

import asyncio
import glob
import os
import traceback
import uuid
from collections import Counter
from typing import List

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import text

from .utils import ENGINE, TABLE_NAME, get_vector_store

DATA_DIR = os.getenv("DATA_DIR", "data")

LOADERS = {
    ".md": UnstructuredMarkdownLoader,
    ".pdf": PyMuPDFLoader,
    ".docx": UnstructuredWordDocumentLoader,
    ".txt": lambda path: TextLoader(path, encoding="utf-8"),
}


def _load_docs(base: str = DATA_DIR) -> List[Document]:
    """Load every supported file under base; its top-level folder is its category."""
    docs: List[Document] = []

    for path in sorted(glob.glob(os.path.join(base, "**", "*"), recursive=True)):
        loader = LOADERS.get(os.path.splitext(path)[1].lower())
        if loader is None or os.path.isdir(path):
            continue

        relative_path = os.path.relpath(path, base)
        category = relative_path.split(os.sep)[0] if os.sep in relative_path else "general"

        try:
            for doc in loader(path).load():
                doc.metadata["category"] = category
                docs.append(doc)
        except Exception:
            print(f"INGEST ERROR: failed to load {path}")
            traceback.print_exc()

    return docs


def _chunk(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    return splitter.split_documents(docs)


def _chunk_ids(chunks: List[Document]) -> List[str]:
    """Stable IDs, so ingesting the same files twice updates rows instead of duplicating them."""
    seen: Counter = Counter()
    ids = []
    for chunk in chunks:
        key = f"{chunk.metadata.get('source')}|{chunk.page_content}"
        ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}|{seen[key]}")))
        seen[key] += 1
    return ids


async def _delete_stale(current_ids: List[str]) -> int:
    """Remove chunks left over from files that were edited or deleted."""
    async with ENGINE.begin() as conn:
        result = await conn.execute(
            text(f'DELETE FROM "{TABLE_NAME}" WHERE NOT (langchain_id = ANY(CAST(:ids AS uuid[])))'),
            {"ids": current_ids},
        )
    return result.rowcount


async def run_ingest_async() -> dict:
    # Parsing files is blocking work, so keep it off the event loop.
    docs = await asyncio.to_thread(_load_docs)
    chunks = _chunk(docs)
    if not chunks:
        raise RuntimeError(f"No documents found in '{DATA_DIR}'")

    ids = _chunk_ids(chunks)
    store = await get_vector_store()
    await store.aadd_documents(chunks, ids=ids)
    removed = await _delete_stale(ids)

    print(f"INGEST: {len(docs)} docs, {len(chunks)} chunks, {removed} stale chunks removed")
    return {"documents": len(docs), "chunks": len(chunks), "removed": removed}
