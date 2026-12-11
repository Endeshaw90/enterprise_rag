# rag_pipeline.py — BSS_RAG High-Precision Synthesis & Anti-Hallucination Pipeline
import logging
import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)

# ──────────────────────────────────────────────────────────────────────────────
# DOMAIN TERM NORMALIZATION MAP
# ──────────────────────────────────────────────────────────────────────────────
BSS_TERM_MAP = {
    r"\bupc\b(?!\s*\))": "Unified Product Catalogue (UPC)",
    r"\buni(fied)?\s*prod(uct)?\s*cat(a?log(ue)?)?\b(?!\s*\(UPC\))": "Unified Product Catalogue (UPC)",
    r"\brating\s*&?\s*char(ging)?\b": "Rating and Charging",
    r"\brating\s*n\s*charging\b": "Rating and Charging",
    r"\bbiling\b": "Billing",
    r"\bbilliing\b": "Billing",
    r"\bcrm\b(?!\s*\))": "Customer Relationship Management (CRM)",
    r"\bordermgmt\b": "Order Management",
    r"\bsdp\b(?!\s*\))": "Service Delivery Platform (SDP)",
    r"\bsbss\b": "BSS",
    r"\bossbss\b": "OSS/BSS",
    r"\bllm\b(?!\s*\))": "Large Language Model (LLM)",
    r"\brag\b(?!\s*\))": "Retrieval-Augmented Generation (RAG)",
    r"\bai engg\b": "AI Engineering",
    r"\bai eng\b": "AI Engineering",
    r"\bai enginnering\b": "AI Engineering",
    r"\bai engieering\b": "AI Engineering",
    r"\bfine tunning\b": "fine-tuning",
    r"\bfinetune\b": "fine-tuning",
    r"\bfinetunning\b": "fine-tuning",
    r"\btelco\b": "Telecom",
    r"\btelcos\b": "Telecom operators",
    r"\bpricin\b": "pricing",
    r"\bprorduct\b": "product",
    r"\bprodcut\b": "product",
    r"\bconfiguartion\b": "configuration",
    r"\bconfiguraiton\b": "configuration",
}

GREETING_WORDS = {
    "hi", "hello", "hey", "greetings", "good morning", "good afternoon",
    "good evening", "who are you", "what can you do", "help", "start", "welcome",
    "howdy", "yo", "sup"
}

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "me", "more", "most",
    "my", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "our", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "tell", "give", "show", "please",
    "explain", "detail", "want", "know", "steps", "step", "list", "using", "used"
}

GENERIC_DOMAIN_WORDS = {
    "system", "platform", "management", "service", "product", "catalogue",
    "catalog", "document", "manual", "section", "overview", "information"
}

SYSTEM_PROMPT = """You are BSS_RAG, an enterprise AI assistant for Safaricom BSS Systems, Telecom Runbooks, and AI Engineering documentation.

CRITICAL ACCURACY & RELEVANCE RULES:
1. DIRECT RELEVANCE ONLY: Answer ONLY the user's specific question. Completely ignore any retrieved passage about a different topic or system.
2. STRICT GROUNDING: State only facts explicitly present in the provided context. Never invent parameters, steps, menus, or commands.
3. CONVERSATION CONTINUITY: Use prior turns only when the current question is a clear follow-up.
4. HONESTY: If the provided context does not fully answer the question, state clearly what is documented and what is missing.

REQUIRED OUTPUT STRUCTURE (Well-Organized & Summarized):
## 📌 Summary
Provide a clear, 2–4 sentence synthesized summary answering the question directly.

### 📋 Key Details & Steps
- Organize all relevant facts, parameters, menus, or numbered procedures clearly using bullet points or numbered steps.
- Include exact commands, configuration names, and values when present in the context.
- Cite sources inline as [DocumentName, Page X].

### 📚 Referenced Sources
- List each cited document and page number used.
"""


# ──────────────────────────────────────────────────────────────────────────────
# QUERY NORMALIZATION & KEYWORD EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def is_conversational_greeting(query: str) -> bool:
    clean_q = re.sub(r"[^\w\s]", "", query.strip().lower())
    words = clean_q.split()
    if not words or len(words) > 4:
        return False
    return clean_q in GREETING_WORDS or any(w in GREETING_WORDS for w in words)


def normalize_query(query: str) -> str:
    corrected = query.strip()
    if "unified product catalogue" in corrected.lower():
        # Avoid expanding UPC if the full name is already present
        patterns = {k: v for k, v in BSS_TERM_MAP.items() if "upc" not in k.lower()}
    else:
        patterns = BSS_TERM_MAP

    for pattern, replacement in patterns.items():
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    return corrected


def detect_query_corrections(original: str, corrected: str) -> Optional[str]:
    if original.strip().lower() != corrected.strip().lower():
        return f"🔍 *Searching for: **\"{corrected}\"***"
    return None


def extract_content_keywords(query: str) -> List[str]:
    """Extracts substantive lowercase keywords from the query (length >= 2, non-stopwords)."""
    words = re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", query.lower())
    # Deduplicate while preserving order
    seen = set()
    result = []
    for w in words:
        if w not in STOPWORDS and w not in seen:
            seen.add(w)
            result.append(w)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# DOCUMENT CLEANER & RELEVANCE FILTER
# ──────────────────────────────────────────────────────────────────────────────

def clean_noise_from_text(text: str) -> str:
    """Strips headers, footers, page stamps, TOC dot-leaders, and copyright markers."""
    noise_patterns = [
        r"oceanofpdf\.com?",
        r"confidential\s+page\s+\d+",
        r"page\s+\d+\s+of\s+\d+",
        r"©\s*\d{4}?\s*.*?technologies",
        r"safaricom\s+ethiopia[^.]{0,40}(upc|bss|um)",
        r"^\s*page\s+\d+\s*$",
        r"all\s+rights\s+reserved\.?",
        r"^\s*\d{1,4}\s*$",
        r"^\s*table\s+of\s+contents\s*$",
        r"6d\s+technologies\s*\|",
        r"(\.{4,}|_{4,})\s*\d+\s*$",
    ]
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        l = line.strip()
        if not l:
            continue
        if not any(re.search(pat, l, re.IGNORECASE) for pat in noise_patterns):
            cleaned.append(l)
    return "\n".join(cleaned)


def score_paragraph_relevance(para: str, query_keywords: List[str]) -> float:
    """Calculates weighted keyword match ratio, down-weighting generic domain terms."""
    if not query_keywords:
        return 0.0
    para_lower = para.lower()
    total_weight = 0.0
    matched_weight = 0.0
    for kw in query_keywords:
        w = 0.4 if kw in GENERIC_DOMAIN_WORDS else 1.0
        total_weight += w
        if re.search(r"\b" + re.escape(kw) + r"\b", para_lower):
            matched_weight += w
    return matched_weight / total_weight if total_weight > 0 else 0.0


def filter_relevant_documents(docs: List[Document], original_query: str) -> List[Document]:
    """
    Filters retrieved documents to retain only genuinely relevant passages.
    Uses original query keywords to avoid expansion-word pollution, while
    preserving high-confidence semantic matches from FAISS.
    """
    if not docs:
        return []

    keywords = extract_content_keywords(original_query)
    if not keywords:
        return []

    specific_kws = [k for k in keywords if k not in GENERIC_DOMAIN_WORDS] or keywords
    min_matches = 2 if len(specific_kws) >= 3 else 1

    relevant = []
    for doc in docs:
        cleaned = clean_noise_from_text(doc.page_content)
        if len(cleaned.strip()) < 40:
            continue
        cleaned_lower = cleaned.lower()

        matched_specific = [
            kw for kw in specific_kws
            if re.search(r"\b" + re.escape(kw) + r"\b", cleaned_lower)
        ]
        matched_all = [
            kw for kw in keywords
            if re.search(r"\b" + re.escape(kw) + r"\b", cleaned_lower)
        ]

        dense_dist = doc.metadata.get("dense_distance")
        strong_semantic = dense_dist is not None and dense_dist <= 0.85

        if len(matched_specific) >= min_matches or (strong_semantic and len(matched_all) >= 1):
            doc.metadata["keyword_matches"] = len(matched_specific)
            doc.metadata["relevance_score"] = score_paragraph_relevance(cleaned, keywords)
            relevant.append(doc)

    relevant.sort(
        key=lambda d: (
            d.metadata.get("keyword_matches", 0),
            d.metadata.get("rrf_score", 0.0),
            d.metadata.get("relevance_score", 0.0),
        ),
        reverse=True,
    )
    return relevant


def build_context_string(retrieved_docs: List[Document]) -> str:
    context_blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        filename = doc.metadata.get("source_filename", "Document")
        page_num = doc.metadata.get("page_number", 1)
        clean_content = clean_noise_from_text(doc.page_content)
        context_blocks.append(
            f"--- PASSAGE {idx} | Source: [{filename}, Page {page_num}] ---\n{clean_content}"
        )
    return "\n\n".join(context_blocks)


def build_conversation_context(chat_history: List[Dict], max_turns: int = 3) -> str:
    if not chat_history:
        return ""
    recent = chat_history[-max_turns:]
    lines = ["CONVERSATION HISTORY (for follow-up context only):"]
    for i, entry in enumerate(recent, start=1):
        q = entry.get("query", "").strip()
        raw_answer = entry.get("response", {}).get("answer", "")
        clean_answer = re.sub(r"#+\s*|\*+|\[.*?\]", "", raw_answer).strip()[:220]
        lines.append(f"[Turn {i}] User: {q} | Assistant: {clean_answer}")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# LLM PROVIDERS
# ──────────────────────────────────────────────────────────────────────────────

def _build_user_message(query: str, context: str, conversation_ctx: str, mode: str) -> str:
    parts = []
    if conversation_ctx:
        parts.append(conversation_ctx)
    parts.append(f"\nVERIFIED RELEVANT DOCUMENT CONTEXT:\n{context}")
    parts.append(f"\nUSER QUESTION: {query}")
    parts.append(f"\nMODE: {mode}")
    parts.append("\nINSTRUCTION: Answer ONLY this question using ONLY the provided context. Discard any unrelated passage.")
    return "\n".join(parts)


def call_groq(query: str, context: str, conversation_ctx: str, api_key: str, mode: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        import urllib.request
        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_message(query, context, conversation_ctx, mode)}
            ],
            "temperature": 0.1,
            "max_tokens": 2000
        }
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key.strip()}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"], None
    except Exception as e:
        logging.error(f"Groq API call failed: {e}")
        return None, f"Groq API error: {e}"


def call_gemini(query: str, context: str, conversation_ctx: str, api_key: str, mode: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        import urllib.request
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key.strip()}"
        full_prompt = f"{SYSTEM_PROMPT}\n\n{_build_user_message(query, context, conversation_ctx, mode)}"
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2000}
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            candidates = data.get("candidates", [])
            if candidates:
                return candidates[0]["content"]["parts"][0]["text"], None
            return None, "Gemini returned no candidates."
    except Exception as e:
        logging.error(f"Gemini API call failed: {e}")
        return None, f"Gemini API error: {e}"


def call_openai(query: str, context: str, conversation_ctx: str, api_key: str, mode: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        import urllib.request
        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_message(query, context, conversation_ctx, mode)}
            ],
            "temperature": 0.1,
            "max_tokens": 2000
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key.strip()}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"], None
    except Exception as e:
        logging.error(f"OpenAI API call failed: {e}")
        return None, f"OpenAI API error: {e}"


def call_ollama(query: str, context: str, conversation_ctx: str, ollama_url: str = "http://localhost:11434") -> Tuple[Optional[str], Optional[str]]:
    try:
        import urllib.request
        payload = {
            "model": "llama3",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_message(query, context, conversation_ctx, "ai_synthesized")}
            ],
            "stream": False
        }
        req = urllib.request.Request(
            f"{ollama_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=35) as resp:
            return json.loads(resp.read()).get("message", {}).get("content", ""), None
    except Exception as e:
        logging.error(f"Ollama API call failed: {e}")
        return None, f"Ollama error: {e}"


def _try_env_llm(query: str, context: str, conversation_ctx: str, mode: str) -> Optional[str]:
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        res, _ = call_groq(query, context, conversation_ctx, groq_key, mode)
        if res:
            return res
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        res, _ = call_gemini(query, context, conversation_ctx, gemini_key, mode)
        if res:
            return res
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        res, _ = call_openai(query, context, conversation_ctx, openai_key, mode)
        if res:
            return res
    return None


# ──────────────────────────────────────────────────────────────────────────────
# HIGH-PRECISION BUILT-IN SYNTHESIZER
# ──────────────────────────────────────────────────────────────────────────────

def built_in_synthesize(query: str, relevant_docs: List[Document], conversation_ctx: str = "") -> str:
    """
    Organized, summarized extractive synthesizer used when no external LLM is configured.
    Produces a structured Summary + Key Details & Steps + Referenced Sources.
    """
    keywords = extract_content_keywords(query)
    all_scored_paras = []
    seen = set()

    for doc in relevant_docs[:5]:
        fname = doc.metadata.get("source_filename", "Document")
        page = doc.metadata.get("page_number", 1)
        cleaned = clean_noise_from_text(doc.page_content)

        raw_blocks = re.split(r"\n{2,}", cleaned)
        for block in raw_blocks:
            block_stripped = block.strip()
            if len(block_stripped) < 40:
                continue

            fp = re.sub(r"\s+", "", block_stripped[:60].lower())
            if fp in seen:
                continue
            seen.add(fp)

            score = score_paragraph_relevance(block_stripped, keywords)
            if score > 0:
                all_scored_paras.append({
                    "text": block_stripped,
                    "file": fname,
                    "page": page,
                    "score": score,
                })

    all_scored_paras.sort(key=lambda x: x["score"], reverse=True)

    if not all_scored_paras:
        return (
            "## ⚠️ No Direct Match Found\n\n"
            f"No verified passage in the indexed documents directly answers **\"{query}\"**."
        )

    best_match = all_scored_paras[0]
    min_support_score = max(0.25, best_match["score"] * 0.45)
    supporting = [p for p in all_scored_paras[1:5] if p["score"] >= min_support_score]

    out = ["## 📌 Summary\n"]
    best_text = best_match["text"]
    is_cli_block = "\n" in best_text and (">>" in best_text or "\\" in best_text or best_text.count("\n") >= 3)

    if is_cli_block:
        first_line = best_text.splitlines()[0].strip()
        out.append(
            f"Below are the documented procedure and commands from **{best_match['file']}** "
            f"(Page {best_match['page']}): *{first_line}*\n"
        )
        out.append("### 📋 Key Details & Steps\n")
        out.append(f"```text\n{best_text}\n```\n")
    else:
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", best_text))
        summary_sents = " ".join(sentences[:3]).strip()
        out.append(f"{summary_sents} *[{best_match['file']}, Page {best_match['page']}]*\n")

        detail_points = []
        if len(sentences) > 3:
            rest = " ".join(sentences[3:7]).strip()
            if rest:
                detail_points.append(f"- {rest} *[{best_match['file']}, Page {best_match['page']}]*")

        for item in supporting:
            t = re.sub(r"\s+", " ", item["text"])
            s_list = re.split(r"(?<=[.!?])\s+", t)
            snippet = " ".join(s_list[:3]).strip()
            if snippet:
                detail_points.append(f"- {snippet} *[{item['file']}, Page {item['page']}]*")

        if detail_points:
            out.append("### 📋 Key Details & Steps\n")
            out.extend(detail_points)
            out.append("")

    # Referenced sources summary
    refs = []
    seen_refs = set()
    for p in [best_match] + supporting:
        ref_key = (p["file"], p["page"])
        if ref_key not in seen_refs:
            seen_refs.add(ref_key)
            refs.append(f"- `{p['file']}` — **Page {p['page']}**")

    out.append("### 📚 Referenced Sources\n")
    out.extend(refs)
    return "\n".join(out)


# ──────────────────────────────────────────────────────────────────────────────
# HIGH-PRECISION DIRECT SOURCE FORMATTER
# ──────────────────────────────────────────────────────────────────────────────

def format_direct_source(query: str, relevant_docs: List[Document]) -> str:
    if not relevant_docs:
        return (
            "## ⚠️ No Direct Document Match Found\n\n"
            f"No passages in the indexed corpus matched **\"{query}\"**."
        )

    seen_keys = set()
    cards = []

    for idx, doc in enumerate(relevant_docs, start=1):
        fname = doc.metadata.get("source_filename", "Document")
        page = doc.metadata.get("page_number", 1)
        chunk_id = doc.metadata.get("chunk_id", f"c{idx}")

        key = f"{fname}_p{page}"
        if key in seen_keys:
            continue
        seen_keys.add(key)

        cleaned = clean_noise_from_text(doc.page_content)
        if len(cleaned.strip()) < 40:
            continue

        cards.append((fname, page, chunk_id, cleaned))
        if len(cards) >= 3:
            break

    if not cards:
        return (
            "## ⚠️ No Direct Document Match Found\n\n"
            f"No passages in the indexed corpus matched **\"{query}\"**."
        )

    out = [
        f"## 🔍 Grounded Source Evidence for: *\"{query}\"*\n",
        f"> Showing **{len(cards)} verified matching passage(s)** from the documents.\n",
    ]

    for idx, (fname, page, chunk_id, cleaned) in enumerate(cards, start=1):
        out.append("---\n")
        out.append(f"### 📄 Source Passage {idx}: `{fname}` (Page {page})\n")
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
        for p in paragraphs[:4]:
            out.append(f"> {p}\n")
        out.append(f"> 🏷️ **Verified Location:** `{fname}` | Page {page} | Chunk ID: `{chunk_id}`\n")

    return "\n".join(out)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE DISPATCHER & CLI COMPATIBILITY WRAPPER
# ──────────────────────────────────────────────────────────────────────────────

def execute_rag(
    query: str,
    retrieved_docs: List[Document],
    mode: str = "direct_source",
    llm_provider: str = "Built-in",
    api_key: str = "",
    chat_history: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    chat_history = chat_history or []

    # 1. Greeting detection
    if is_conversational_greeting(query):
        return {
            "answer": (
                "👋 **Hello! Welcome to BSS_RAG — Grounded Knowledge Assistant.**\n\n"
                "Ask me about **UPC**, **Rating & Charging**, **Billing**, **SDP**, or **DB Operations** "
                "and I will answer strictly from your indexed documents."
            ),
            "citations": [],
            "mode": mode,
            "grounded": True,
            "query_corrected": None,
        }

    # 2. Normalize query & detect typos
    corrected_query = normalize_query(query)
    correction_notice = detect_query_corrections(query, corrected_query)

    # 3. Filter retrieved documents using original query terms (avoids expansion pollution)
    relevant_docs = filter_relevant_documents(retrieved_docs, query)

    if not relevant_docs:
        return {
            "answer": (
                "## ⚠️ No Direct Match Found\n\n"
                f"I searched the indexed documentation for **\"{query}\"**, "
                "but did not find any directly relevant passages.\n\n"
                "**Suggestions:**\n"
                "- Try more specific terms or module names.\n"
                "- Confirm the document is in `BSS_docs` and click **🔄 Ingest New Documents**."
            ),
            "citations": [],
            "mode": mode,
            "grounded": False,
            "query_corrected": correction_notice,
        }

    # 4. Extract citations for genuinely relevant documents only
    citations = []
    seen_cit_keys = set()
    for idx, doc in enumerate(relevant_docs[:5], start=1):
        fname = doc.metadata.get("source_filename", "Document")
        page = doc.metadata.get("page_number", 1)
        chunk_id = doc.metadata.get("chunk_id", f"c{idx}")
        full_path = doc.metadata.get("full_path", "")
        full_content = clean_noise_from_text(doc.page_content)
        cit_key = f"{fname}_p{page}"
        if cit_key in seen_cit_keys:
            continue
        seen_cit_keys.add(cit_key)
        citations.append({
            "key": f"[{fname}, Page {page}]",
            "filename": fname,
            "page": page,
            "chunk_id": chunk_id,
            "full_path": full_path,
            "snippet": full_content[:300],
            "full_content": full_content,
        })

    context_str = build_context_string(relevant_docs[:5])
    conversation_ctx = build_conversation_context(chat_history, max_turns=3)

    # 5. Direct Source mode
    if mode == "direct_source":
        answer = format_direct_source(corrected_query, relevant_docs[:3])
        return {
            "answer": answer,
            "citations": citations,
            "mode": "Direct Source Extraction",
            "grounded": True,
            "query_corrected": correction_notice,
        }

    # 6. AI Synthesized mode (LLM or Built-in)
    answer = None
    llm_error = None
    wants_external = any(p in llm_provider for p in ("Groq", "Gemini", "OpenAI", "Ollama"))

    if "Groq" in llm_provider:
        if api_key.strip():
            answer, llm_error = call_groq(corrected_query, context_str, conversation_ctx, api_key, mode)
        else:
            llm_error = "No Groq API key provided"
    elif "Gemini" in llm_provider:
        if api_key.strip():
            answer, llm_error = call_gemini(corrected_query, context_str, conversation_ctx, api_key, mode)
        else:
            llm_error = "No Gemini API key provided"
    elif "OpenAI" in llm_provider:
        if api_key.strip():
            answer, llm_error = call_openai(corrected_query, context_str, conversation_ctx, api_key, mode)
        else:
            llm_error = "No OpenAI API key provided"
    elif "Ollama" in llm_provider:
        answer, llm_error = call_ollama(corrected_query, context_str, conversation_ctx)

    # Try env LLM if user didn't supply a key or selected Built-in
    if not answer and "Built-in" not in llm_provider:
        env_ans = _try_env_llm(corrected_query, context_str, conversation_ctx, mode)
        if env_ans:
            answer = env_ans
            llm_error = None

    # High-precision built-in extractive fallback
    if not answer:
        answer = built_in_synthesize(corrected_query, relevant_docs, conversation_ctx)
        if wants_external and llm_error:
            answer = f"> ℹ️ *Using Built-in Extractive Synthesizer ({llm_error}).*\n\n{answer}"

    return {
        "answer": answer,
        "citations": citations,
        "mode": "AI Synthesized Notes",
        "grounded": True,
        "query_corrected": correction_notice,
    }


class _RAGChainWrapper:
    """Compatibility wrapper providing .invoke({'query': ...}) for CLI and eval scripts."""

    def __init__(self, vectorstore, bm25_engine=None, mode: str = "generative_ai"):
        self.vectorstore = vectorstore
        self.mode = mode
        if bm25_engine is not None:
            self.bm25_engine = bm25_engine
        else:
            from sparse_search import BM25SearchEngine
            self.bm25_engine = BM25SearchEngine()
            if vectorstore and hasattr(vectorstore, "docstore") and hasattr(vectorstore.docstore, "_dict"):
                docs = list(vectorstore.docstore._dict.values())
                if docs:
                    self.bm25_engine.index_documents(docs)

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        from hybrid_retriever import hybrid_retrieve
        query = inputs.get("query", "")
        search_q = normalize_query(query)
        docs = hybrid_retrieve(search_q, self.vectorstore, self.bm25_engine, top_k=6)
        res = execute_rag(query, docs, mode=self.mode)
        return {"result": res["answer"], **res}


def build_rag(vectorstore, bm25_engine=None, mode: str = "generative_ai") -> _RAGChainWrapper:
    """Builds a ready-to-invoke RAG pipeline backed by FAISS + BM25."""
    return _RAGChainWrapper(vectorstore=vectorstore, bm25_engine=bm25_engine, mode=mode)
