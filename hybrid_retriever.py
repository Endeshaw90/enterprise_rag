# hybrid_retriever.py - High-Precision Hybrid Search with Relevance Gating
import hashlib
from typing import List
from langchain_core.documents import Document
from sparse_search import BM25SearchEngine, is_toc_or_boilerplate

# Squared L2 distance threshold for normalized all-MiniLM-L6-v2 embeddings:
# L2^2 = 2 * (1 - cosine_sim). 1.10 corresponds to cosine_sim >= 0.45.
MAX_L2_DISTANCE = 1.10


def _doc_key(doc: Document) -> str:
    if doc.metadata.get("chunk_hash"):
        return doc.metadata["chunk_hash"]
    if doc.metadata.get("chunk_id"):
        return doc.metadata["chunk_id"]
    raw = (
        doc.page_content
        + str(doc.metadata.get("source_filename", ""))
        + str(doc.metadata.get("page_number", ""))
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def hybrid_retrieve(
    query: str,
    vectorstore,
    bm25_engine: BM25SearchEngine,
    top_k: int = 4,
    k_rrf: int = 60,
) -> List[Document]:
    """
    Combines FAISS Dense Search + BM25 Sparse Search using Reciprocal Rank Fusion (RRF),
    filtering out TOC/boilerplate pages and low-similarity noise.
    """
    rrf_scores = {}
    doc_map = {}
    matched_dense_ids = set()
    matched_sparse_ids = set()

    # 1. Dense Search (FAISS) with score thresholding & TOC filtering
    if vectorstore:
        try:
            dense_results_with_score = vectorstore.similarity_search_with_score(query, k=top_k * 3)
            valid_dense = []
            for doc, distance in dense_results_with_score:
                if distance <= MAX_L2_DISTANCE and not is_toc_or_boilerplate(doc.page_content):
                    doc.metadata["dense_distance"] = float(distance)
                    valid_dense.append(doc)

            for rank, doc in enumerate(valid_dense):
                doc_id = _doc_key(doc)
                doc_map[doc_id] = doc
                matched_dense_ids.add(doc_id)
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k_rrf + rank + 1))
        except Exception as e:
            print(f"[Hybrid Search Error] FAISS search failed: {e}")

    # 2. Sparse Search (BM25) with exact keyword matching
    if bm25_engine:
        sparse_results = bm25_engine.search(query, top_k=top_k * 2)
        for rank, (doc, score) in enumerate(sparse_results):
            if is_toc_or_boilerplate(doc.page_content):
                continue
            doc_id = _doc_key(doc)
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            doc_map[doc_id].metadata["bm25_score"] = float(score)
            matched_sparse_ids.add(doc_id)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k_rrf + rank + 1))

    if not rrf_scores:
        return []

    # 3. Intersecting Boost: chunks matched by BOTH semantic & keyword search are highest confidence
    for doc_id in rrf_scores:
        if doc_id in matched_dense_ids and doc_id in matched_sparse_ids:
            rrf_scores[doc_id] *= 1.5

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    top_score = rrf_scores[sorted_ids[0]]

    # Only keep documents within 55% of the top RRF score (prevents padding with weak tail chunks)
    final_docs = []
    for did in sorted_ids[:top_k]:
        if rrf_scores[did] >= top_score * 0.55:
            doc_map[did].metadata["rrf_score"] = round(rrf_scores[did], 5)
            final_docs.append(doc_map[did])

    return final_docs
