# sparse_search.py - BM25 Keyword Search with Stopword Filtering and Relevance Thresholds
import re
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it",
    "its", "itself", "let's", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "were", "weren't", "what", "when", "where",
    "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours",
    "yourself", "yourselves", "tell", "give", "show", "please", "explain", "detail",
    "steps", "step", "need", "want", "know", "using", "used", "use"
}


def is_toc_or_boilerplate(text: str) -> bool:
    """Detects Table of Contents pages, dot-leader indexes, and empty/boilerplate chunks."""
    if not text or len(text.strip()) < 30:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True
    toc_lines = sum(
        1 for ln in lines
        if re.search(r"(\.{4,}|_{4,})\s*\d+\s*$", ln)
        or re.match(r"^(table\s+of\s+contents|list\s+of\s+(figures|tables)|revision\s+history)$", ln, re.I)
    )
    return (toc_lines / len(lines)) >= 0.35


class BM25SearchEngine:
    def __init__(self):
        self.bm25 = None
        self.documents: List[Document] = []
        self._doc_tokens: List[set] = []

    def _tokenize(self, text: str, filter_stops: bool = True) -> List[str]:
        tokens = re.findall(r"\b[A-Za-z0-9_\-]{2,}\b", text.lower())
        if filter_stops:
            tokens = [t for t in tokens if t not in STOPWORDS]
        return tokens

    def index_documents(self, documents: List[Document]):
        self.documents = [d for d in documents if not is_toc_or_boilerplate(d.page_content)]
        corpus = [self._tokenize(doc.page_content, filter_stops=True) for doc in self.documents]
        self._doc_tokens = [set(toks) for toks in corpus]
        if corpus:
            self.bm25 = BM25Okapi(corpus)
            print(f"[BM25] Indexed {len(self.documents)} document chunks (filtered {len(documents) - len(self.documents)} TOC/boilerplate).")

    def add_documents(self, new_documents: List[Document]):
        if not new_documents:
            return
        filtered = [d for d in new_documents if not is_toc_or_boilerplate(d.page_content)]
        if not filtered:
            return
        self.documents.extend(filtered)
        corpus = [self._tokenize(doc.page_content, filter_stops=True) for doc in self.documents]
        self._doc_tokens = [set(toks) for toks in corpus]
        if corpus:
            self.bm25 = BM25Okapi(corpus)
            print(f"[BM25] Updated BM25 index. Total chunks: {len(self.documents)}")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        if not self.bm25 or not self.documents:
            return []

        tokenized_query = self._tokenize(query, filter_stops=True)
        if not tokenized_query:
            tokenized_query = self._tokenize(query, filter_stops=False)
            if not tokenized_query:
                return []

        query_set = set(tokenized_query)
        min_overlap = 2 if len(query_set) >= 3 else 1

        scores = self.bm25.get_scores(tokenized_query)
        scored_docs = []
        for idx, (doc, score) in enumerate(zip(self.documents, scores)):
            if score <= 0:
                continue
            overlap = len(query_set & self._doc_tokens[idx])
            if overlap < min_overlap:
                continue
            scored_docs.append((doc, float(score)))

        if not scored_docs:
            return []

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        max_score = scored_docs[0][1]

        # Strict cutoff: must be at least 35% of max score and >= 1.0 to avoid weak keyword noise
        cutoff = max(1.0, max_score * 0.35)
        return [item for item in scored_docs[:top_k] if item[1] >= cutoff]
