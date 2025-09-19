# app.py
import streamlit as st
import pandas as pd
from document_processor import extract_text_from_pdf, extract_data_from_excel, chunk_document
from qa_engine import RetrieverQA, simple_numeric_qa
import tempfile
import os

st.set_page_config(page_title="Financial Document Q&A", layout="wide")

st.title("Financial Document Q&A Assistant")
st.markdown(
    "Upload PDF or Excel files (Income Statement, Balance Sheet, Cash Flow). "
    "Ask natural-language questions about revenue, profit, expenses, comparisons, etc."
)

# Sidebar settings
st.sidebar.header("Settings")
use_ollama = st.sidebar.checkbox("Enable Ollama (requires local ollama)", value=False)
num_chunks = st.sidebar.slider("Max retrieval chunks", min_value=1, max_value=8, value=4)

# File uploader
uploaded_files = st.file_uploader(
    "Upload one or more financial documents (PDF or Excel):",
    accept_multiple_files=True,
    type=["pdf", "xlsx", "xls"],
)

# Initialize session state
if "docs" not in st.session_state:
    st.session_state.docs = []  # text chunks for retrieval
if "dfs" not in st.session_state:
    st.session_state.dfs = {}  # structured DataFrames
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "history" not in st.session_state:
    st.session_state.history = []


def process_files(files):
    docs = []
    structured_dfs = {}
    for f in files:
        name = f.name
        suffix = name.split('.')[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix='.' + suffix) as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        try:
            if suffix == "pdf":
                text = extract_text_from_pdf(tmp_path)
                chunks = chunk_document(text, source=name)
                docs.extend(chunks)
            else:
                # Excel -> read sheets as DataFrames
                tables = extract_data_from_excel(tmp_path)
                for sheet_name, df in tables.items():
                    structured_dfs[f"{name}::{sheet_name}"] = df
                    # still create text chunks for retrieval
                    txt = f"Sheet: {sheet_name}\n" + df.to_string(index=False)
                    chunks = chunk_document(txt, source=f"{name}::{sheet_name}")
                    docs.extend(chunks)
        except Exception as e:
            st.error(f"Error processing {name}: {e}")
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return docs, structured_dfs


# Button to process files
if st.button("Process uploaded files"):
    if not uploaded_files:
        st.warning("Please upload at least one file first.")
    else:
        with st.spinner("Extracting text and building retrieval index..."):
            docs, dfs = process_files(uploaded_files)
            st.session_state.docs = docs
            st.session_state.dfs = dfs  # ✅ store structured data
            if docs:
                st.session_state.retriever = RetrieverQA.from_documents(docs)
                st.success(f"Processed {len(docs)} chunks across {len(dfs)} sheets. Retriever ready.")
            else:
                st.warning("No text extracted from uploaded files.")

# Show extracted docs preview
if st.session_state.docs:
    st.subheader("Extracted document chunks (preview)")
    preview_df = pd.DataFrame(
        [{"source": d["source"], "text_preview": d["text"][:400]} for d in st.session_state.docs]
    )
    st.dataframe(preview_df.head(10))

# Chat interface
st.subheader("Ask a question about the uploaded financial documents")
question = st.text_input("Your question:", key="question_input")
col1, col2 = st.columns([1, 4])
with col1:
    ask_button = st.button("Ask")
with col2:
    st.write("Hints: Try questions like 'What is total revenue?', 'What was net income last year?', 'Compare expenses and revenue.'")

if ask_button and question.strip():
    if not st.session_state.docs:
        st.warning("No documents processed. Upload and press 'Process uploaded files' first.")
    else:
        with st.spinner("Retrieving relevant information..."):
            retriever: RetrieverQA = st.session_state.retriever
            retrieved = retriever.retrieve(question, top_k=num_chunks)

        # Try numeric extractor first
        numeric_answer = simple_numeric_qa(question, retrieved)
        if numeric_answer:
            st.session_state.history.append(("user", question))
            st.session_state.history.append(("assistant", numeric_answer))
            st.success("Answer (numeric extractor):")
            st.write(numeric_answer)
        else:
            # Fallback to RAG-based answer
            if use_ollama:
                try:
                    answer = retriever.answer_with_ollama(question, retrieved)
                    mode = "Ollama"
                except Exception as e:
                    st.error("Ollama call failed. Falling back to local generator.")
                    answer = retriever.local_answer(question, retrieved)
                    mode = "Local"
            else:
                answer = retriever.local_answer(question, retrieved)
                mode = "Local"

            st.session_state.history.append(("user", question))
            st.session_state.history.append(("assistant", answer))
            st.info(f"Answer ({mode}):")
            st.write(answer)

# Show chat history
if st.session_state.history:
    st.subheader("Conversation history")
    
    for role, text in st.session_state.history[::-1]:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")

st.markdown("---")
st.caption("This app uses local processing. For better generative answers, configure Ollama and enable it in the sidebar. See README for setup.")
