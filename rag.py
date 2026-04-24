"""
Core RAG pipeline for AI Document Assistant.
Handles PDF ingestion, vector indexing, and Q&A retrieval.
"""

import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.documents import Document

# ── Config ────────────────────────────────────────────────────────────
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL       = "gpt-4o-mini"

# ── Document Processing ───────────────────────────────────────────────

def load_pdf(file_path: str) -> List[Document]:
    """Load a PDF file and return list of Document objects."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return pages


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: List[Document]) -> FAISS:
    """Embed chunks and store in FAISS vector index."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str = "faiss_index"):
    vectorstore.save_local(path)


def load_vectorstore(path: str = "faiss_index") -> FAISS:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)

# ── QA Chain ──────────────────────────────────────────────────────────

def build_qa_chain(vectorstore: FAISS) -> ConversationalRetrievalChain:
    """Build a conversational RAG chain with memory."""
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False,
    )
    return chain


def ask(chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Ask a question against the loaded documents.
    Returns answer + source page references.
    """
    result = chain.invoke({"question": question})
    sources = list({
        doc.metadata.get("page", "?") + 1
        for doc in result.get("source_documents", [])
        if doc.metadata.get("page") is not None
    })
    return {
        "answer": result["answer"],
        "source_pages": sorted(sources),
    }

# ── Pipeline shortcut ─────────────────────────────────────────────────

def ingest_pdf(file_path: str) -> ConversationalRetrievalChain:
    """One-shot: load PDF → chunk → embed → build QA chain."""
    docs   = load_pdf(file_path)
    chunks = chunk_documents(docs)
    vs     = build_vectorstore(chunks)
    chain  = build_qa_chain(vs)
    return chain, len(docs), len(chunks)
