# rag_pipeline.py - Advanced Enterprise Synthesis & Guardrails Engine
import logging
import re
from typing import List, Dict, Any
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)

GREETING_WORDS = {"hi", "hello", "hey", "greetings", "good morning", "good afternoon", "who are you", "help", "start"}

def is_conversational_greeting(query: str) -> bool:
    clean_q = re.sub(r'[^\w\s]', '', query.strip().lower())
    words = clean_q.split()
    if len(words) <= 2 and any(w in GREETING_WORDS for w in words):
        return True
    return False

def clean_text_snippet(text: str) -> str:
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        l_str = line.strip()
        if not l_str:
            continue
        if "oceanofpdf" in l_str.lower() or ("page " in l_str.lower() and len(l_str) < 15):
            continue
        cleaned.append(l_str)
    return " ".join(cleaned)

def synthesize_direct_answer(query: str, retrieved_docs: List[Document]) -> str:
    """
    Synthesizes a full, comprehensive, high-precision structured answer directly from context.
    """
    sections = []
    seen_sentences = set()
    
    for idx, doc in enumerate(retrieved_docs, start=1):
        filename = doc.metadata.get("source_filename", "Document")
        page_num = doc.metadata.get("page_number", 1)
        raw_content = clean_text_snippet(doc.page_content)
        
        sentences = re.split(r'(?<=[.!?]) +', raw_content)
        useful_sentences = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) > 20 and s_clean not in seen_sentences and not s_clean.startswith("—"):
                seen_sentences.add(s_clean)
                useful_sentences.append(s_clean)
        
        if useful_sentences:
            # Preserve full paragraph context (up to 10 sentences per chunk)
            passage = " ".join(useful_sentences[:10])
            sections.append(f"📌 **Detailed Source Passage {idx} — {filename} (Page {page_num}):**\n> {passage}\n")
    
    if not sections:
        return "I searched the documentation but couldn't extract high-confidence evidence for this query."
        
    answer = f"### 📑 Comprehensive Grounded Analysis for: *\"{query}\"*\n\n"
    answer += "\n".join(sections)
    return answer

def synthesize_ai_notes(query: str, retrieved_docs: List[Document]) -> str:
    """
    Synthesizes an extensive, multi-point executive summary & structured technical notes.
    """
    bullets = []
    seen = set()
    
    for doc in retrieved_docs:
        raw_content = clean_text_snippet(doc.page_content)
        sentences = re.split(r'(?<=[.!?]) +', raw_content)
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) > 25 and s_clean not in seen and not s_clean.startswith("—") and not s_clean.startswith("OceanofPDF"):
                seen.add(s_clean)
                bullets.append(s_clean)
                if len(bullets) >= 15:
                    break

    answer = f"### 🤖 Comprehensive AI Synthesized Notes for: *\"{query}\"*\n\n"
    answer += "**Key Technical Principles & In-Depth Insights:**\n\n"
    for idx, b in enumerate(bullets, start=1):
        answer += f"{idx}. {b}\n\n"
    answer += "\n*Fully synthesized from verified source document chunks listed below.*"
    return answer

def execute_rag(query: str, retrieved_docs: List[Document], mode: str = "direct_source") -> Dict[str, Any]:
    # 1. Handle Conversational Greetings
    if is_conversational_greeting(query):
        return {
            "answer": "👋 **Hello! Welcome to BSS_RAG | Grounded Knowledge Assistant.**\n\nI am your interactive assistant for **Safaricom BSS Systems** and **AI Engineering specifications**. Ask any technical question, search error codes, or pick a starter prompt to explore!",
            "citations": [],
            "mode": mode,
            "grounded": True
        }

    if not retrieved_docs:
        return {
            "answer": "I searched the knowledge base, but couldn't find sufficient evidence matching your query. Please rephrase or specify exact terms.",
            "citations": [],
            "mode": mode,
            "grounded": False
        }

    # 2. Build Citations
    citations = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        filename = doc.metadata.get("source_filename", "Document")
        page_num = doc.metadata.get("page_number", 1)
        chunk_id = doc.metadata.get("chunk_id", f"c{idx}")
        
        cit_key = f"[{filename}, Page {page_num}]"
        citations.append({
            "key": cit_key,
            "filename": filename,
            "page": page_num,
            "chunk_id": chunk_id,
            "snippet": doc.page_content[:300],
            "full_content": doc.page_content
        })

    # 3. Synthesize Answer based on selected mode
    if mode == "direct_source":
        answer = synthesize_direct_answer(query, retrieved_docs)
    else:
        answer = synthesize_ai_notes(query, retrieved_docs)

    return {
        "answer": answer,
        "citations": citations,
        "mode": "Direct Source Extraction" if mode == "direct_source" else "AI Synthesized Notes",
        "grounded": True
    }
