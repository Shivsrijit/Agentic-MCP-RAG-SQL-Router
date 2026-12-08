# PDF parser, RecursiveCharacterTextSplitter chunker, and Qdrant hybrid indexer.
# Keeps pure chunking logic (`chunk_pages`) separate from storage/Qdrant I/O so
# tests can verify page tracking, overlap, and deterministic UUIDs completely offline.

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import uuid
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pymupdf
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import AsyncQdrantClient, models

from backend.core.llm import Embedder, get_embedder
from backend.core.logging import get_logger, setup_logging
from backend.ingestion.storage import StorageBackend, get_storage_backend

logger = get_logger("ingestion.indexer")

# Fixed UUID namespace so the same (doc_id, page, chunk_index) always gets the same Qdrant ID
POINT_NAMESPACE = uuid.UUID("8f4e2a10-6b3c-4d91-9e5a-1b7c3d4e5f60")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)


@dataclass(frozen=True)
class PageText:
    # Handling extracted text for a single 1-based PDF page.

    doc_id: str
    doc_name: str
    page: int
    text: str
    storage_key: str = ""


@dataclass(frozen=True)
class DocumentChunk:
    # Handling one chunk ready to embed and upsert into Qdrant.

    point_id: str
    doc_id: str
    doc_name: str
    page: int
    chunk_index: int
    storage_key: str
    text: str


@dataclass(frozen=True)
class SparseVectorData:
    # Handling minimal sparse vector representation compatible with Qdrant SparseVector.

    indices: list[int]
    values: list[float]


class SparseEmbedder(Protocol):
    # Handling protocol for BM25 / sparse keyword encoders.

    async def embed_documents(self, texts: list[str]) -> list[SparseVectorData]: ...

    async def embed_query(self, text: str) -> SparseVectorData: ...


class FastEmbedSparse:
    # Handling live BM25 sparse encoder backed by `fastembed` (`Qdrant/bm25`).

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)

    async def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        # Handling encode document chunks into BM25 sparse vectors.
        if not texts:
            return []

        def _run() -> list[SparseVectorData]:
            return [
                SparseVectorData(indices=vec.indices.tolist(), values=vec.values.tolist())
                for vec in self._model.embed(texts)
            ]

        return await asyncio.to_thread(_run)

    async def embed_query(self, text: str) -> SparseVectorData:
        # Handling encode a search query into a BM25 sparse vector.

        def _run() -> SparseVectorData:
            vec = next(self._model.query_embed(text))
            return SparseVectorData(indices=vec.indices.tolist(), values=vec.values.tolist())

        return await asyncio.to_thread(_run)


class SimpleBM25Sparse:
    # Handling offline token-hashing sparse encoder used when `FAKE_MODELS=1` (zero downloads).

    def _encode(self, text: str) -> SparseVectorData:
        # Keep hyphenated codes like `pol-ret-14` whole AND index individual sub-tokens
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens: list[str] = []
        for tok in raw_tokens:
            tokens.append(tok)
            if "-" in tok:
                tokens.extend(tok.split("-"))

        counts = Counter(tokens)
        if not counts:
            return SparseVectorData(indices=[], values=[])

        # Map each token to a deterministic positive 31-bit bucket index
        bucketed: dict[int, float] = {}
        for token, freq in counts.items():
            idx = zlib.crc32(token.encode()) & 0x7FFFFFFF
            bucketed[idx] = bucketed.get(idx, 0.0) + float(freq)

        sorted_items = sorted(bucketed.items())
        return SparseVectorData(
            indices=[k for k, _ in sorted_items],
            values=[v for _, v in sorted_items],
        )

    async def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        # Handling encode document chunks deterministically offline.
        return [self._encode(t) for t in texts]

    async def embed_query(self, text: str) -> SparseVectorData:
        # Handling encode a query deterministically offline.
        return self._encode(text)


def get_sparse_embedder(cfg: Any | None = None) -> SparseEmbedder:
    # Returning `SimpleBM25Sparse` in fake mode, otherwise `FastEmbedSparse`.
    from backend.core.config import settings as default_settings

    active = cfg or default_settings
    if active.fake_models:
        return SimpleBM25Sparse()
    return FastEmbedSparse()


def make_doc_id(doc_name: str) -> str:
    # Building a stable document ID from the document filename.
    return hashlib.sha256(doc_name.encode()).hexdigest()[:16]


def make_point_id(doc_id: str, page: int, chunk_index: int) -> str:
    # Generating a deterministic UUIDv5 point ID so re-indexing never duplicates chunks.
    return str(uuid.uuid5(POINT_NAMESPACE, f"{doc_id}:{page}:{chunk_index}"))


def extract_pdf_pages(
    pdf_bytes: bytes,
    *,
    doc_id: str,
    doc_name: str,
    storage_key: str = "",
) -> list[PageText]:
    # Extracting text page-by-page from raw PDF bytes using PyMuPDF (1-based page numbers).
    pages: list[PageText] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            pages.append(
                PageText(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page=page_idx,
                    text=text,
                    storage_key=storage_key,
                )
            )
    return pages


def chunk_pages(
    pages: list[PageText],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    # Splitting extracted pages into overlapping chunks while preserving page metadata.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[DocumentChunk] = []
    for page in pages:
        if not page.text or not page.text.strip():
            continue
        raw_splits = splitter.split_text(page.text)
        chunk_idx = 0
        for piece in raw_splits:
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(
                DocumentChunk(
                    point_id=make_point_id(page.doc_id, page.page, chunk_idx),
                    doc_id=page.doc_id,
                    doc_name=page.doc_name,
                    page=page.page,
                    chunk_index=chunk_idx,
                    storage_key=page.storage_key,
                    text=cleaned,
                )
            )
            chunk_idx += 1
    return chunks


async def ensure_collection(
    client: AsyncQdrantClient,
    collection_name: str,
    embed_dim: int,
) -> None:
    # Creating the Qdrant collection with named `dense` and `sparse` (IDF) vectors if absent.
    exists = await client.collection_exists(collection_name)
    if exists:
        return
    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(size=embed_dim, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )


async def index_document_bytes(
    pdf_bytes: bytes,
    *,
    doc_name: str,
    storage_key: str,
    qdrant: AsyncQdrantClient,
    collection_name: str,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder,
    embed_dim: int,
    doc_id: str | None = None,
    batch_size: int = 32,
) -> int:
    # Parsing chunk, embed (dense + BM25), and upsert a PDF into Qdrant. Returns chunk count.
    resolved_doc_id = doc_id or make_doc_id(doc_name)
    pages = extract_pdf_pages(
        pdf_bytes,
        doc_id=resolved_doc_id,
        doc_name=doc_name,
        storage_key=storage_key,
    )
    chunks = chunk_pages(pages)
    if not chunks:
        return 0

    await ensure_collection(qdrant, collection_name, embed_dim)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        dense_vecs = await embedder.embed_documents(texts)
        sparse_vecs = await sparse_embedder.embed_documents(texts)

        points = [
            models.PointStruct(
                id=chunk.point_id,
                vector={
                    "dense": dense,
                    "sparse": models.SparseVector(
                        indices=sparse.indices,
                        values=sparse.values,
                    ),
                },
                payload={
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "storage_key": chunk.storage_key,
                    "text": chunk.text,
                },
            )
            for chunk, dense, sparse in zip(batch, dense_vecs, sparse_vecs, strict=True)
        ]
        await qdrant.upsert(collection_name=collection_name, points=points)

    logger.info(
        "indexed_document",
        extra={"doc_name": doc_name, "chunks": len(chunks), "collection": collection_name},
    )
    return len(chunks)


async def hybrid_search(
    *,
    qdrant: AsyncQdrantClient,
    collection_name: str,
    query: str,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    # Running dense + sparse prefetch with RRF fusion and return normalized result dicts.
    clamped_k = max(1, min(int(top_k), 10))
    dense_vec = await embedder.embed_query(query)
    sparse_vec = await sparse_embedder.embed_query(query)

    # Pull slightly wider candidate pools from each branch before RRF merges them
    prefetch_limit = max(clamped_k * 3, 10)
    response = await qdrant.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", limit=prefetch_limit),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices,
                    values=sparse_vec.values,
                ),
                using="sparse",
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=clamped_k,
        with_payload=True,
    )

    results: list[dict[str, Any]] = []
    for pt in response.points:
        payload = pt.payload or {}
        results.append(
            {
                "doc_name": str(payload.get("doc_name", "")),
                "page": int(payload.get("page", 1)),
                "score": round(float(pt.score), 4),
                "text": str(payload.get("text", "")),
                "chunk_id": str(pt.id),
            }
        )
    return results


async def index_path(
    target_path: Path,
    *,
    storage: StorageBackend,
    qdrant: AsyncQdrantClient,
    collection_name: str,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder,
    embed_dim: int,
) -> dict[str, int]:
    # Storing and index a single PDF or all PDFs inside a directory.
    pdf_files = [target_path] if target_path.is_file() else sorted(target_path.glob("*.pdf"))

    counts: dict[str, int] = {}
    for pdf_file in pdf_files:
        raw_bytes = pdf_file.read_bytes()
        storage_key = await storage.save(pdf_file.name, raw_bytes)
        n_chunks = await index_document_bytes(
            raw_bytes,
            doc_name=pdf_file.name,
            storage_key=storage_key,
            qdrant=qdrant,
            collection_name=collection_name,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            embed_dim=embed_dim,
        )
        counts[pdf_file.name] = n_chunks
    return counts


async def _cli_main(args: argparse.Namespace) -> None:
    from backend.core.config import settings

    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    storage = get_storage_backend(settings)
    embedder = get_embedder(settings)
    sparse_embedder = get_sparse_embedder(settings)

    qdrant_url = args.qdrant_url or settings.qdrant_url
    if qdrant_url == ":memory:":
        qdrant = AsyncQdrantClient(":memory:")
    else:
        qdrant = AsyncQdrantClient(
            url=qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

    try:
        counts = await index_path(
            Path(args.path),
            storage=storage,
            qdrant=qdrant,
            collection_name=settings.qdrant_collection,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            embed_dim=settings.resolved_embed_dim,
        )
        for name, n in counts.items():
            print(f"Indexed {name}: {n} chunks")
    finally:
        await qdrant.close()


def main() -> None:
    # Handling cLI entrypoint: `python -m backend.ingestion.indexer <path_to_pdfs>`.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Index PDFs into Qdrant hybrid collection.")
    parser.add_argument("path", help="PDF file or directory of PDFs to index.")
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="Override QDRANT_URL (e.g. ':memory:' or 'http://localhost:6333').",
    )
    args = parser.parse_args()
    asyncio.run(_cli_main(args))


if __name__ == "__main__":
    main()
