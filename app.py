# app.py — ClassSense (Show/Hide answers + shuffled MCQ options)

import os, io, csv
import streamlit as st
from utils import (
    extract_text_from_pdf, extract_text_from_txt, clean_text,
    summarize_extractive, generate_quiz_questions, answer_question_naive,
    llm_summarize, llm_answer_from_context, llm_quiz_structured,
    shuffle_mcq_options,   # <-- make sure this exists in utils.py
)

st.set_page_config(page_title="ClassSense", layout="wide")
st.title("ClassSense – AI-Powered Learning Assistant (MVP)")

# ---- Simple Login for Demo ----
import streamlit as st

# Hardcoded demo credentials (username: password)
USER_CREDENTIALS = {
    "cameron": "baseball2025",
    "demo": "demo"
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():
    st.title("ClassSense Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
            st.session_state.logged_in = True
            st.success("Login successful!")
            st.rerun()
        else:
            st.error("Invalid username or password.")

if not st.session_state.logged_in:
    login()
    st.stop()  # Stop the rest of the app until logged in


# ---- Session state ----
if "text" not in st.session_state: st.session_state.text = ""
if "summary" not in st.session_state: st.session_state.summary = ""
if "quiz" not in st.session_state: st.session_state.quiz = []           # list of dicts
if "quiz_has_options" not in st.session_state: st.session_state.quiz_has_options = False
if "show_answers" not in st.session_state: st.session_state.show_answers = False

# ---- Upload ----
uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
if uploaded:
    path = f"/tmp/{uploaded.name}"
    with open(path, "wb") as f: f.write(uploaded.getbuffer())
    extracted = extract_text_from_pdf(path) if uploaded.name.lower().endswith(".pdf") else extract_text_from_txt(path)
    st.session_state.text = clean_text(extracted)
    st.success("File loaded.")
    with st.expander("Extracted text preview"):
        t = st.session_state.text
        st.write(t[:2000] + ("..." if len(t) > 2000 else ""))

# ---- OpenAI toggle ----
use_llm = st.toggle("Use OpenAI (requires OPENAI_API_KEY)", value=False)
if use_llm and not os.getenv("OPENAI_API_KEY"):
    st.warning("OPENAI_API_KEY not set. Using local mode.")
    use_llm = False

# ---- Summarize & Q&A ----
col1, col2 = st.columns(2)

with col1:
    st.subheader("Summarize")
    if st.button("Generate Summary", disabled=not bool(st.session_state.text)):
        try:
            st.session_state.summary = (
                llm_summarize(st.session_state.text) if use_llm
                else summarize_extractive(st.session_state.text, max_sentences=6)
            )
            st.write(st.session_state.summary or "No summary produced.")
        except Exception as e:
            st.error(f"Summary failed: {e}")

    if st.session_state.summary:
        st.download_button(
            "Download summary (.txt)",
            st.session_state.summary,
            file_name="summary.txt",
            mime="text/plain"
        )

with col2:
    st.subheader("Q&A")
    q = st.text_input("Ask a question about the uploaded content:")
    if st.button("Answer", disabled=not bool(st.session_state.text)):
        try:
            ans = (
                llm_answer_from_context(st.session_state.text, q) if use_llm
                else answer_question_naive(st.session_state.text, q)
            )
            st.write(ans or "No answer produced.")
        except Exception as e:
            st.error(f"Q&A failed: {e}")

# ---- Quiz ----
st.subheader("Quiz Generator")
num_q = st.slider("Number of questions", 3, 10, 5)

def quiz_to_csv(rows):
    buf = io.StringIO(); w = csv.writer(buf)
    # If MCQ options exist, include them
    if rows and "options" in rows[0]:
        w.writerow(["question","A","B","C","D","correct_letter"])
        for r in rows:
            correct = "ABCD"[r["answer_index"]]
            w.writerow([r["question"], *r["options"], correct])
    else:
        w.writerow(["question","answer"])
        for r in rows:
            w.writerow([r["question"], r["answer"]])
    return buf.getvalue()

if st.button("Generate Quiz", disabled=not bool(st.session_state.text)):
    try:
        st.session_state.show_answers = False
        if use_llm:
            # Structured MCQ from OpenAI (supports hide/reveal)
            items = llm_quiz_structured(st.session_state.text, num_q=num_q)
            # Shuffle options so the correct letter isn't always A
            if items:
                items = shuffle_mcq_options(items)   # <-- shuffle + fix answer_index
            st.session_state.quiz = items or []
            st.session_state.quiz_has_options = bool(st.session_state.quiz)
        else:
            # Local fill-in-the-blank (no options)
            st.session_state.quiz = generate_quiz_questions(st.session_state.text, num_q=num_q)
            st.session_state.quiz_has_options = False

        if not st.session_state.quiz and not use_llm:
            st.info("Could not generate questions. Try a different file.")
    except Exception as e:
        st.error(f"Quiz failed: {e}")

# ---- Render quiz (works for both local + OpenAI) ----
if st.session_state.quiz:
    st.markdown("---")
    st.markdown("### Quiz")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Show Answers"): st.session_state.show_answers = True
    with c2:
        if st.button("Hide Answers"): st.session_state.show_answers = False

    if st.session_state.quiz_has_options:
        # OpenAI MCQ format (with shuffled choices)
        for i, item in enumerate(st.session_state.quiz, 1):
            st.markdown(f"**Q{i}.** {item['question']}")
            for idx, opt in enumerate(item["options"]):
                letter = "ABCD"[idx]
                st.markdown(f"- **{letter}.** {opt}")
            if st.session_state.show_answers:
                st.markdown(f"*Correct:* **{'ABCD'[item['answer_index']]}**")
    else:
        # Local format (no options)
        for i, qa in enumerate(st.session_state.quiz, 1):
            st.markdown(f"**Q{i}.** {qa['question']}")
            if st.session_state.show_answers:
                st.markdown(f"*Answer:* {qa['answer']}")

    st.download_button(
        "Download quiz (.csv)",
        quiz_to_csv(st.session_state.quiz),
        "quiz.csv",
        "text/csv"
    )

st.caption("Ethical note: Use this tool to aid studying, not to complete graded work. No data is stored.")
