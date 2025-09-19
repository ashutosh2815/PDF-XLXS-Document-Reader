"""
RetrieverQA: builds a small semantic retrieval index using sentence-transformers + faiss.
Provides:
- from_documents(docs): creates index from docs (list of {'id','source','text'})
- retrieve(query, top_k)
- local_answer(query, retrieved_chunks): simple template-based answer generator
- answer_with_ollama(query, retrieved_chunks): optional hook (user-configurable)

Also provides simple_numeric_qa(question, retrieved_chunks): a fast extractor that finds
numbers like Revenue, Net Income, Profit, EPS, etc., and returns concise answers.
"""

from typing import List, Dict, Optional, Tuple
import re
import numpy as np
import streamlit as st

# optional heavy libs
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    EMBED_AVAILABLE = True
except Exception:
    EMBED_AVAILABLE = False

# ---------------------------
# RetrieverQA
# ---------------------------
class RetrieverQA:
    def __init__(self, docs: List[Dict], model_name: str = "all-MiniLM-L6-v2"):
        self.docs = docs  # list of dicts with 'id','source','text'
        self.model_name = model_name
        if EMBED_AVAILABLE:
            self.model = SentenceTransformer(model_name)
            self._build_index()
        else:
            self.model = None
            self.index = None

    @classmethod
    def from_documents(cls, docs: List[Dict], model_name: str = "all-MiniLM-L6-v2"):
        return cls(docs, model_name=model_name)

    def _build_index(self):
        texts = [d["text"] for d in self.docs]
        self.embeddings = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        # normalize vectors for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        """
        Return top_k most relevant chunks as list of docs with score.
        If embeddings unavailable, fallback to simple keyword scoring.
        """
        if EMBED_AVAILABLE and self.index is not None:
            q_emb = self.model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q_emb)
            D, I = self.index.search(q_emb, top_k)
            idxs = I[0].tolist()
            results = []
            for idx, score in zip(idxs, D[0].tolist()):
                if idx < 0 or idx >= len(self.docs):
                    continue
                d = dict(self.docs[idx])
                d["score"] = float(score)
                results.append(d)
            return results
        else:
            # Simple keyword overlap fallback
            q_words = set(re.findall(r'\w+', query.lower()))
            scored = []
            for d in self.docs:
                txt_words = set(re.findall(r'\w+', d["text"].lower()))
                overlap = len(q_words & txt_words)
                scored.append((overlap, d))
            scored.sort(key=lambda x: x[0], reverse=True)
            res = []
            for overlap, d in scored[:top_k]:
                dd = dict(d)
                dd["score"] = overlap
                res.append(dd)
            return res

    def local_answer(self, question: str, retrieved: List[Dict]) -> str:
        """
        Simple local generator that composes an answer using retrieved contexts.
        It tries to produce a short, accurate summary focusing on numbers and keywords.
        """
        # Aggregate retrieved text
        context = "\n\n".join([f"Source: {d['source']}\n{d['text']}" for d in retrieved])
        # Try numeric extraction
        num_ans = simple_numeric_qa(question, retrieved)
        if num_ans:
            return num_ans
        # Otherwise, heuristically extract the most relevant sentences
        sents = []
        for d in retrieved:
            for sent in re.split(r'(?<=[\.\n])\s+', d['text']):
                sents.append((keyword_score(question, sent), sent.strip()))
        sents.sort(key=lambda x: x[0], reverse=True)
        top_sents = [s for score, s in sents[:3] if score > 0]
        if top_sents:
            return " ".join(top_sents)
        if retrieved:
            txt = retrieved[0]['text']
            return txt[:1000] + ("..." if len(txt) > 1000 else "")
        return "No answer available from the uploaded documents."

    def answer_with_ollama(self, question: str, retrieved: List[Dict], model: str = "llama2") -> str:
        import subprocess
        ctx = "\n\n".join([f"Source: {d['source']}\n{d['text']}" for d in retrieved])
        prompt = f"""You are a helpful assistant specialized in financial documents.
Use the following context to answer the question precisely and concisely.

Context:
{ctx}

Question: {question}

Answer concisely. If not found, say 'Information not found in documents.'"""
        cmd = ["ollama", "run", model, "--prompt", prompt]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Ollama error: {proc.stderr}")
        return proc.stdout.strip()

# ---------------------------
# Helpers
# ---------------------------
def keyword_score(query: str, text: str) -> int:
    q_words = set(re.findall(r'\w+', query.lower()))
    t_words = set(re.findall(r'\w+', text.lower()))
    return len(q_words & t_words)

def simple_numeric_qa(question: str, retrieved: List[Dict]) -> Optional[str]:
    """
    Improved numeric QA:
    1. Uses structured DataFrames if available (st.session_state.dfs).
    2. Matches metric keywords and year columns.
    3. Falls back to text-based regex if DataFrames are not available.
    """
    q = question.lower()
    metrics = [
        "revenue", "net income", "profit", "gross profit", "operating income",
        "ebit", "ebitda", "expenses", "cost of goods sold", "cogs",
        "total assets", "total liabilities", "cash", "cash flow"
    ]

    # Detect metric & year from question
    found_metric = None
    for m in metrics:
        if m in q:
            found_metric = m
            break

    years = re.findall(r'20\d{2}', question)
    target_year = years[0] if years else None

    # ✅ Structured Data Lookup
    if "dfs" in st.session_state and st.session_state.dfs:
        for sheet, df in st.session_state.dfs.items():
            for i, row in df.iterrows():
                row_text = " ".join([str(x).lower() for x in row.to_list()])
                if found_metric and found_metric in row_text:
                    if target_year and target_year in df.columns:
                        try:
                            value = df.loc[i, target_year]
                            return f"{found_metric.title()} in {target_year}: {value:,} (source: {sheet})"
                        except KeyError:
                            continue
                    else:
                        values = ", ".join([f"{col}: {row[col]}" for col in df.columns])
                        return f"{found_metric.title()} — {values} (source: {sheet})"

    # Fallback: text search in retrieved chunks
    numbers_found = []
    for d in retrieved:
        sents = re.split(r'(?<=[\.\n])\s+', d['text'])
        for sent in sents:
            for m in re.finditer(r'(\d{1,3}(?:,\d{3})*|\d+)', sent):
                num = m.group(0)
                numbers_found.append((sent, num, d['source']))

    if found_metric:
        for sent, num, src in numbers_found:
            if found_metric in sent.lower():
                return f"{found_metric.title()} — {num} (source: {src})"

    if numbers_found:
        uniq = []
        seen = set()
        for sent, num, src in numbers_found:
            key = (num, src)
            if key not in seen:
                seen.add(key)
                uniq.append((num, src, sent[:80]))
        top = uniq[:3]
        lines = [f"{n} (source: {s}) — {sn}" for n, s, sn in top]
        return "Numbers found:\n" + "\n".join(lines)

    return None
