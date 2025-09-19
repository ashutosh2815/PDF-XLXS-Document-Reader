# document_processor.py
import pdfplumber
import pandas as pd
import re
from typing import List, Dict
from math import ceil

def extract_text_from_pdf(path: str) -> str:
    """Extract text from a PDF using pdfplumber."""
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                texts.append(txt)
            # try extracting tables to text if present
            try:
                tables = page.extract_tables()
                for t in tables:
                    df = pd.DataFrame(t[1:], columns=t[0]) if t and len(t) > 1 else None
                    if df is not None:
                        texts.append(df.to_string(index=False))
            except Exception:
                pass
    return "\n\n".join(texts)

# document_processor.py
def extract_data_from_excel(path: str) -> Dict[str, pd.DataFrame]:
    """Read all sheets from Excel and return dictionary of DataFrames (cleaned)."""
    xl = pd.read_excel(path, sheet_name=None)
    cleaned = {}
    for sheet, df in xl.items():
        if not isinstance(df, pd.DataFrame):
            continue
        df = df.dropna(how='all').dropna(axis=1, how='all')
        # Ensure columns are strings
        df.columns = df.columns.astype(str)
        cleaned[sheet] = df
    return cleaned


def chunk_document(text: str, source: str = "unknown", chunk_size: int = 600) -> List[Dict]:
    """
    Split a long text into chunks for retrieval.
    chunk_size ~ number of words per chunk.
    """
    # basic normalization
    text = re.sub(r'\n{2,}', '\n', text.strip())
    words = text.split()
    if not words:
        return []
    chunks = []
    n_chunks = ceil(len(words) / chunk_size)
    for i in range(n_chunks):
        start = i * chunk_size
        chunk_words = words[start:start + chunk_size]
        chunks.append({
            "id": f"{source}_{i}",
            "source": source,
            "text": " ".join(chunk_words)
        })
    return chunks
