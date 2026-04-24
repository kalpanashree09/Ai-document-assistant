# 📄 AI Document Assistant

A **full-stack RAG application** that lets users upload PDF documents and ask natural language questions. Answers are grounded in the document content with source page references — no hallucinations.

> Built by Kalpana Shree | [LinkedIn](https://linkedin.com/in/kalpana-shree-70b038267) | [GitHub](https://github.com/kalpanashree09)

---

## ✨ Features

- **PDF ingestion** — upload any PDF, automatically chunked and indexed
- **FAISS vector search** — fast semantic retrieval of relevant passages
- **Conversational memory** — ask follow-up questions naturally
- **Source citations** — every answer shows which pages it came from
- **FastAPI backend** — production-ready async REST API with session management
- **Streamlit UI** — clean chat interface with document stats

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
┌─────────────────────────────────────────┐
│           RAG Pipeline                   │
│                                          │
│  PyPDF → Chunking → OpenAI Embeddings   │
│              │                           │
│              ▼                           │
│         FAISS Index                      │
│              │                           │
│    User Question → Similarity Search     │
│              │                           │
│         Top-k Chunks → GPT-4o-mini      │
│              │                           │
│         Grounded Answer + Sources        │
└─────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/kalpanashree09/ai-document-assistant
cd ai-document-assistant
pip install -r requirements.txt
```

### 2. Set API key
```bash
cp .env.example .env
# Add your OpenAI API key to .env
```

### 3. Run Streamlit UI
```bash
streamlit run app.py
```

### 4. Or run FastAPI
```bash
uvicorn api:app --reload
# Docs at http://localhost:8000/docs
```

## 📡 API Usage

**Upload a PDF:**
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf" \
  -F "openai_api_key=sk-..."
# Returns: { "session_id": "abc-123", "pages": 12, "chunks": 87 }
```

**Ask a question:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc-123", "question": "What are the main conclusions?"}'
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Embedding model | OpenAI text-embedding-3-small |
| LLM | OpenAI GPT-4o-mini |
| Vector store | FAISS (Facebook AI Similarity Search) |
| RAG framework | LangChain |
| PDF parsing | PyPDF |
| Backend | FastAPI |
| Frontend | Streamlit |

## 📁 Project Structure

```
ai-document-assistant/
├── rag.py            # Core RAG pipeline (ingest, chunk, embed, retrieve)
├── app.py            # Streamlit chat UI
├── api.py            # FastAPI REST API with session management
├── requirements.txt
├── .env.example
└── README.md
```

## 💡 Key Technical Decisions

- **Chunk size 1000 / overlap 150** — balances context richness vs retrieval precision
- **text-embedding-3-small** — 5x cheaper than ada-002 with better performance
- **FAISS over Pinecone/Weaviate** — zero infrastructure, runs fully local
- **ConversationBufferMemory** — maintains chat history for follow-up questions
- **k=4 retrieved chunks** — enough context without exceeding token limits

---

*This project demonstrates production RAG patterns: document ingestion, semantic chunking, vector retrieval, and grounded generation — directly applicable to enterprise AI applications.*
