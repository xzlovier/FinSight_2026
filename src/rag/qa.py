"""Grounded Q&A with quote-then-answer citations and strict abstention (Proof Task C6)."""

from __future__ import annotations

import os
import re
from typing import Optional

from pydantic import BaseModel

from src.rag.retriever import HybridRetriever, RetrievedChunk

_STOPWORDS = {
    "what", "is", "the", "of", "in", "for", "and", "to", "a", "an", "on", "at", "by",
    "was", "were", "are", "how", "much", "many", "which", "who", "when", "where", "why",
    "does", "do", "did", "has", "have", "from", "with", "about", "its", "their", "give",
    "show", "tell", "me", "report", "reported", "fy25", "crore", "inr", "consolidated",
}

_FY_RE = re.compile(r"\bfy\s*(\d{2})\b", re.IGNORECASE)
_OUT_OF_UNIVERSE_FIRMS = {
    "reliance", "pidilite", "navin", "upl", "basf", "dow", "infosys", "tcs", "atul", "vinati"
}


class GroundedAnswer(BaseModel):
    """Structured grounded response with verbatim evidence quote and abstention flag."""

    question: str
    abstained: bool
    answer: str
    quote: Optional[str] = None
    citations: list[dict[str, str | int]] = []
    reason: str = ""


def _content_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def _has_grounding_gap(question: str, hits: list[RetrievedChunk]) -> Optional[str]:
    """Detect out-of-scope years, out-of-universe firms, or weak lexical/semantic overlap."""
    q_lower = question.lower()

    # Check requested fiscal years not present in corpus (corpus covers FY25)
    fy_matches = _FY_RE.findall(q_lower)
    for fy_num in fy_matches:
        if fy_num != "25":
            return f"Requested period FY{fy_num} is outside indexed FY25 filings."

    # Check out-of-universe company mentions
    q_words = set(re.findall(r"[a-z]+", q_lower))
    unknown_firms = q_words & _OUT_OF_UNIVERSE_FIRMS
    if unknown_firms:
        return f"Entity {sorted(unknown_firms)} is not in the 5-firm indexed corpus."

    if not hits:
        return "No matching chunks retrieved."

    top = hits[0]
    top_bm25 = max((h.bm25_score for h in hits), default=0.0)
    top_dense = max((h.dense_sim for h in hits), default=0.0)
    if top_bm25 < 1.0 and top_dense < 0.25:
        return "Retrieval confidence below grounding threshold."

    # Check that core non-firm question concepts appear in top-3 retrieved text
    combined_text = " ".join(h.chunk.text.lower() for h in hits[:3])
    q_concepts = _content_tokens(question) - {
        "deepak", "nitrite", "gnfc", "srf", "aarti", "industries", "tata", "chemicals", "ltd", "limited"
    }
    if q_concepts:
        overlap = sum(1 for tok in q_concepts if tok in combined_text)
        if overlap == 0 or (len(q_concepts) >= 2 and overlap / len(q_concepts) < 0.34):
            return "Retrieved context lacks sufficient concept coverage for the question."

    # Ensure top hit is actually relevant to the question
    if top.score <= 0:
        return "Zero retrieval score."
    return None


def _extract_best_quote(question: str, chunk_text: str) -> str:
    """Pick the sentence or table row from the top chunk with highest token overlap."""
    q_tokens = _content_tokens(question)
    lines = [ln.strip() for ln in chunk_text.splitlines() if ln.strip() and not ln.strip().startswith("|---")]
    best_line = lines[0] if lines else chunk_text[:200]
    best_hits = -1
    for line in lines:
        line_tokens = _content_tokens(line)
        overlap = len(q_tokens & line_tokens)
        if overlap > best_hits:
            best_hits = overlap
            best_line = line
    return best_line


def answer_with_grounding(
    question: str,
    retriever: HybridRetriever,
    firm_id: Optional[str] = None,
    top_k: int = 5,
    use_llm: bool = False,
) -> GroundedAnswer:
    """Quote-then-answer grounded Q&A with explicit 'insufficient evidence' abstention."""
    hits = retriever.retrieve_hybrid(question, top_k=top_k, firm_id=firm_id)
    gap = _has_grounding_gap(question, hits)
    if gap is not None:
        return GroundedAnswer(
            question=question,
            abstained=True,
            answer="insufficient evidence",
            quote=None,
            citations=[],
            reason=gap,
        )

    citations = [
        {
            "firm_id": h.chunk.firm_id,
            "fy": h.chunk.fy,
            "section": h.chunk.section,
            "page": h.chunk.page,
            "chunk_id": h.chunk.chunk_id,
        }
        for h in hits[:3]
    ]
    top_chunk = hits[0].chunk
    quote = _extract_best_quote(question, top_chunk.text)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if use_llm and api_key and not api_key.startswith("your_"):
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        context_block = "\n\n".join(
            f"[{h.chunk.firm_id} | {h.chunk.fy} | {h.chunk.section} | p.{h.chunk.page}]\n{h.chunk.text}"
            for h in hits[:3]
        )
        prompt = (
            "Answer ONLY from the context below. First output an exact verbatim quote, then a concise answer "
            "with unit and page citation. If the context does not contain the answer, reply strictly with "
            "'insufficient evidence'.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}"
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        text_out = (resp.text or "").strip()
        if "insufficient evidence" in text_out.lower():
            return GroundedAnswer(
                question=question,
                abstained=True,
                answer="insufficient evidence",
                quote=None,
                citations=[],
                reason="Model abstained based on context.",
            )
        return GroundedAnswer(
            question=question,
            abstained=False,
            answer=text_out,
            quote=quote,
            citations=citations,
            reason="Grounded LLM response.",
        )

    # Offline quote-then-answer response
    answer_text = (
        f"Quote [{top_chunk.firm_id}, {top_chunk.fy}, {top_chunk.section}, p.{top_chunk.page}]: "
        f"\"{quote}\" -> Grounded result from {top_chunk.firm_name} ({top_chunk.scope}, p.{top_chunk.page})."
    )
    return GroundedAnswer(
        question=question,
        abstained=False,
        answer=answer_text,
        quote=quote,
        citations=citations,
        reason="Grounded deterministic quote-then-answer.",
    )
