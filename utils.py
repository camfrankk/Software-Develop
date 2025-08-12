# utils.py — ClassSense utilities (local + OpenAI + structured MCQ)

import os
import re
import json
import random
from typing import List
from collections import Counter
from PyPDF2 import PdfReader
from openai import OpenAI


# =========================
# OpenAI helpers
# =========================
def _get_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    return OpenAI(api_key=key)


def _chunk(text: str, max_chars: int = 12000) -> List[str]:
    """Simple character-based chunker."""
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


# =========================
# LLM features
# =========================
def llm_summarize(text: str, max_sentences: int = 6, model: str = "gpt-4o-mini") -> str:
    """Summarize with OpenAI (concise, grounded)."""
    client = _get_client()
    context = text[:12000]
    prompt = (
        f"Summarize the following class material in about {max_sentences} short sentences. "
        "Use plain English and do not add facts not present in the text.\n\n"
        f"CONTENT:\n\"\"\"\n{context}\n\"\"\""
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def llm_answer_from_context(text: str, question: str, model: str = "gpt-4o-mini") -> str:
    """Q&A constrained to the provided context."""
    client = _get_client()
    context = text[:12000]
    prompt = (
        "Answer ONLY using the provided context. If the answer is not in the context, "
        'reply: "I don’t know based on the uploaded content." Keep it to 2–4 sentences.\n\n'
        f"CONTEXT:\n\"\"\"\n{context}\n\"\"\"\n\nQUESTION: {question}"
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def llm_quiz_structured(text: str, num_q: int = 5, model: str = "gpt-4o-mini"):
    """
    Ask OpenAI for MCQs in a strict JSON schema so the UI can hide/reveal answers.

    Returns list of objects:
      {
        "question": str,
        "options": [str, str, str, str],  # plain option texts (no A)/B) prefix)
        "answer_index": int               # 0..3 (A..D)
      }
    """
    client = _get_client()
    context = text[:12000]

    system_rules = (
        "You generate multiple-choice questions from the user's context. "
        "Return ONLY strict JSON that validates to the provided schema. "
        "No markdown, no prose, no code fences."
    )
    user_prompt = f"""
Create {num_q} multiple-choice questions (4 options each) from the CONTEXT.
Return ONLY JSON in this exact schema, nothing else:

{{
  "questions": [
    {{
      "question": "string",
      "options": ["option A text", "option B text", "option C text", "option D text"],
      "answer_index": 0
    }}
  ]
}}

Rules:
- Exactly 4 options per question.
- answer_index is 0..3 (0=A, 1=B, 2=C, 3=D).
- Base every question strictly on the context.
- Keep wording concise.

CONTEXT:
\"\"\"{context}\"\"\"
""".strip()

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_rules},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content.strip()

    # Try to parse JSON (handle accidental code fences too)
    try:
        data = json.loads(content)
    except Exception:
        fenced = re.search(r"\{.*\}", content, flags=re.S)
        if not fenced:
            raise RuntimeError("Could not parse quiz JSON from model output.")
        data = json.loads(fenced.group(0))

    questions = data.get("questions", [])
    cleaned = []
    for q in questions:
        qtext = (q.get("question") or "").strip()
        opts = q.get("options") or []
        idx = q.get("answer_index")
        if (
            qtext
            and isinstance(opts, list)
            and len(opts) == 4
            and isinstance(idx, int)
            and 0 <= idx <= 3
        ):
            cleaned.append(
                {
                    "question": qtext,
                    "options": [str(o).strip() for o in opts],
                    "answer_index": idx,
                }
            )
    return cleaned


def llm_quiz(text: str, num_q: int = 5, model: str = "gpt-4o-mini") -> str:
    """
    Legacy (markdown) quiz for fallback:
    Produces numbered questions, A./B./C./D. options, and 'Correct Answer: X'.
    """
    client = _get_client()
    context = text[:12000]
    prompt = (
        f"Create {num_q} multiple-choice questions (A–D) from the context. "
        "Write options labeled 'A.', 'B.', 'C.', 'D.' and include a final line "
        "'Correct Answer: <LETTER>' for each question.\n\n"
        f"CONTEXT:\n\"\"\"\n{context}\n\"\"\""
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def parse_markdown_quiz(md: str):
    """
    Parse markdown MCQs of the form:
      1. Question text...
      A. option
      B. option
      C. option
      D. option
      Correct Answer: B

    Returns structured list matching llm_quiz_structured() output schema:
      [{"question": str, "options": [str,str,str,str], "answer_index": int}]
    """
    lines = [l.strip() for l in md.splitlines() if l.strip()]
    out = []
    i = 0
    while i < len(lines):
        # Match '1. ...' or 'Q1: ...'
        if re.match(r'^(\d+\.\s+|q\d+:\s+)', lines[i], flags=re.I):
            qtext = re.sub(r'^(\d+\.\s+|q\d+:\s+)', '', lines[i], flags=re.I).strip()
            i += 1
            opts = []
            while i < len(lines) and re.match(r'^[A-D][\).\s]', lines[i], flags=re.I):
                # strip the leading "A) " / "B. " / etc.
                opts.append(re.sub(r'^[A-D][\).\s]\s*', '', lines[i], flags=re.I).strip())
                i += 1
            ans_letter = None
            if i < len(lines):
                m = re.search(r'Correct\s*Answer\s*:\s*([A-D])', lines[i], flags=re.I)
                if m:
                    ans_letter = m.group(1).upper()
                    i += 1
            if qtext and len(opts) == 4 and ans_letter in "ABCD":
                out.append(
                    {
                        "question": qtext,
                        "options": opts,  # plain texts, no A)/B) prefix
                        "answer_index": "ABCD".index(ans_letter),
                    }
                )
        else:
            i += 1
    return out


# =========================
# Local extractive features
# =========================
def extract_text_from_pdf(path: str) -> str:
    out = []
    reader = PdfReader(path)
    for p in reader.pages:
        out.append(p.extract_text() or "")
    return "\n".join(out).strip()


def extract_text_from_txt(path: str) -> str:
    return open(path, "r", encoding="utf-8", errors="ignore").read()


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def summarize_extractive(text: str, max_sentences: int = 5) -> str:
    if not text:
        return ""
    sents = split_sentences(text)
    if len(sents) <= max_sentences:
        return " ".join(sents)
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    freq = Counter(words)
    scores = {}
    for s in sents:
        toks = re.findall(r"\b[a-zA-Z]{3,}\b", s.lower())
        if not toks:
            continue
        scores[s] = sum(freq[t] for t in toks) / max(1, len(toks))
    top = sorted(scores, key=scores.get, reverse=True)[:max_sentences]
    ordered = [s for s in sents if s in top]
    return " ".join(ordered)


def generate_quiz_questions(text: str, num_q: int = 5):
    """Local fill-in-the-blank quiz (no choices)."""
    sents = split_sentences(text)
    cands = [s for s in sents if len(s.split()) >= 6] or sents
    random.shuffle(cands)
    out = []
    for s in cands:
        toks = re.findall(r"\b[A-Za-z][A-Za-z\-]{3,}\b", s)
        if not toks:
            continue
        caps = [t for t in toks if t[0].isupper()]
        pool = caps or toks
        target = random.choice(pool)
        blank = re.sub(re.escape(target), "_____", s, count=1)
        if 25 <= len(blank) <= 220:
            out.append({"question": blank, "answer": target})
        if len(out) >= num_q:
            break
    return out


def answer_question_naive(text: str, question: str, max_sentences: int = 3) -> str:
    """Very simple keyword-overlap Q&A (offline)."""
    if not text or not question:
        return ""
    q = set(re.findall(r"\b[a-zA-Z]{3,}\b", question.lower()))
    sents = split_sentences(text)
    scored = []
    for s in sents:
        toks = set(re.findall(r"\b[a-zA-Z]{3,}\b", s.lower()))
        overlap = len(q & toks)
        if overlap:
            scored.append((overlap, s))
    if not scored:
        return "I'm not sure based on the uploaded content. Try rephrasing."
    scored.sort(key=lambda x: x[0], reverse=True)
    return " ".join([s for _, s in scored[:max_sentences]])


def shuffle_mcq_options(items, seed=None):
    """Shuffle options for each MCQ and update answer_index accordingly."""
    import random
    if seed is not None:
        random.seed(seed)
    out = []
    for it in items:
        opts = it["options"][:]
        correct_idx = it["answer_index"]
        order = [0, 1, 2, 3]
        random.shuffle(order)
        shuffled = [opts[i] for i in order]
        new_idx = order.index(correct_idx)
        out.append({
            "question": it["question"],
            "options": shuffled,
            "answer_index": new_idx,
        })
    return out

