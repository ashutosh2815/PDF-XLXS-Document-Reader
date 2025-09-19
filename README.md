# 📊 Financial Document Q&A Assistant

A Streamlit web app that allows you to upload PDF or Excel financial documents (Income Statement, Balance Sheet, Cash Flow)
and ask natural-language questions like:
- "What is total revenue in 2023?"
- "Compare net income and revenue."
- "Show all expenses data."

## 🚀 Features
- Supports PDF and Excel files
- Automatically chunks and indexes documents
- Semantic search using sentence-transformers + FAISS
- Numeric extractor for precise answers (works directly with Excel data)
- Optional Ollama support for LLM-powered answers

## 🛠️ Setup & Installation

1. **Clone / Download the project folder**

2. **Install dependencies**
```bash
pip install -r requirements.txt
