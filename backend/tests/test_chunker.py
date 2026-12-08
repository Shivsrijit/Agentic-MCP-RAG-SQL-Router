# Unit tests for PDF chunking, storage backends, deterministic Qdrant upserts, and hybrid search.

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from backend.core.llm import FakeEmbedder
from backend.ingestion.indexer import (
    PageText,
    SimpleBM25Sparse,
    chunk_pages,
    hybrid_search,
    index_path,
)
from backend.ingestion.storage import LocalStorage
from backend.scripts.make_sample_pdfs import generate_all_sample_pdfs


def test_chunk_pages_preserves_metadata_overlap_and_drops_empty() -> None:
    """Chunking keeps 1-based page numbers, respects overlap, and drops blank pages/chunks."""
    # Build text long enough to split across multiple 800-char chunks
    long_text = " ".join(f"sentence_{i}_policy_details" for i in range(90))
    pages = [
        PageText(doc_id="doc1", doc_name="policy.pdf", page=1, text="   \n\t  ", storage_key="k1"),
        PageText(doc_id="doc1", doc_name="policy.pdf", page=2, text=long_text, storage_key="k1"),
    ]

    chunks_a = chunk_pages(pages, chunk_size=800, chunk_overlap=150)
    chunks_b = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

    # Empty page 1 must be skipped entirely
    assert all(c.page == 2 for c in chunks_a)
    assert len(chunks_a) >= 2
    assert [c.chunk_index for c in chunks_a] == list(range(len(chunks_a)))
    assert all(c.doc_name == "policy.pdf" and c.storage_key == "k1" for c in chunks_a)

    # Re-chunking the exact same input must yield identical deterministic point IDs
    assert [c.point_id for c in chunks_a] == [c.point_id for c in chunks_b]

    # Adjacent chunks should share overlapping characters from the tail of chunk 0
    tail_snippet = chunks_a[0].text[-60:]
    assert tail_snippet in chunks_a[1].text


async def test_local_storage_roundtrip_and_traversal_guard(tmp_path: Path) -> None:
    """LocalStorage saves/reads files safely and rejects path traversal."""
    store = LocalStorage(tmp_path)
    key = await store.save("sub/test.pdf", b"%PDF-1.4")
    assert key == "sub/test.pdf"
    assert await store.exists(key) is True
    assert await store.load(key) == b"%PDF-1.4"
    assert await store.list_keys() == ["sub/test.pdf"]

    with pytest.raises(ValueError, match="Unsafe"):
        await store.save("../escape.pdf", b"bad")


async def test_qdrant_indexing_is_idempotent_and_hybrid_search_works(tmp_path: Path) -> None:
    """Indexing the 3 sample PDFs twice yields no duplicates, and hybrid search finds exact codes."""
    pdf_dir = tmp_path / "pdfs"
    storage_dir = tmp_path / "storage"
    generate_all_sample_pdfs(pdf_dir)

    storage = LocalStorage(storage_dir)
    embedder = FakeEmbedder(dim=64)
    sparse = SimpleBM25Sparse()
    qdrant = AsyncQdrantClient(":memory:")
    collection = "test_enterprise_docs"

    try:
        counts_first = await index_path(
            pdf_dir,
            storage=storage,
            qdrant=qdrant,
            collection_name=collection,
            embedder=embedder,
            sparse_embedder=sparse,
            embed_dim=64,
        )
        first_info = await qdrant.get_collection(collection)
        assert first_info.points_count == sum(counts_first.values())
        assert first_info.points_count >= 6

        # Index the exact same PDFs a second time — point count must stay identical
        await index_path(
            pdf_dir,
            storage=storage,
            qdrant=qdrant,
            collection_name=collection,
            embedder=embedder,
            sparse_embedder=sparse,
            embed_dim=64,
        )
        second_info = await qdrant.get_collection(collection)
        assert second_info.points_count == first_info.points_count

        # Semantic + keyword query for electronics return window
        win_hits = await hybrid_search(
            qdrant=qdrant,
            collection_name=collection,
            query="electronics return window",
            embedder=embedder,
            sparse_embedder=sparse,
            top_k=3,
        )
        assert len(win_hits) >= 1
        assert any(h["doc_name"] == "Return_and_Refund_Policy.pdf" for h in win_hits)

        # Exact-term policy code query (tests BM25 sparse branch)
        code_hits = await hybrid_search(
            qdrant=qdrant,
            collection_name=collection,
            query="SLA-STD-57",
            embedder=embedder,
            sparse_embedder=sparse,
            top_k=3,
        )
        assert code_hits[0]["doc_name"] == "Shipping_and_SLA_Guidelines.pdf"
        assert "SLA-STD-57" in code_hits[0]["text"]
    finally:
        await qdrant.close()
