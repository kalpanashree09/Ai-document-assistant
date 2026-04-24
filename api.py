"""
FastAPI backend for AI Document Assistant.
Run: uvicorn api:app --reload
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os, tempfile, uuid
from rag import ingest_pdf, ask, build_qa_chain, load_vectorstore, save_vectorstore

app = FastAPI(title="AI Document Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# In-memory session store (use Redis in production)
sessions: dict = {}

class QuestionRequest(BaseModel):
    session_id: str
    question: str

class QuestionResponse(BaseModel):
    session_id: str
    answer: str
    source_pages: list[int]

@app.get("/")
def root():
    return {"message": "AI Document Assistant API", "docs": "/docs"}

@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    openai_api_key: str = Form(...),
):
    """Upload and index a PDF. Returns a session_id for follow-up questions."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    os.environ["OPENAI_API_KEY"] = openai_api_key

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(await file.read())
        tmp_path = f.name

    try:
        chain, n_pages, n_chunks = ingest_pdf(tmp_path)
        session_id = str(uuid.uuid4())
        sessions[session_id] = {"chain": chain, "history": []}
        return {
            "session_id": session_id,
            "filename": file.filename,
            "pages": n_pages,
            "chunks": n_chunks,
            "message": "Document indexed successfully. Use session_id to ask questions.",
        }
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        os.unlink(tmp_path)

@app.post("/ask", response_model=QuestionResponse)
def ask_question(req: QuestionRequest):
    """Ask a question against an already-uploaded document."""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(404, "Session not found. Please upload a document first.")
    try:
        result = ask(session["chain"], req.question)
        return QuestionResponse(
            session_id=req.session_id,
            answer=result["answer"],
            source_pages=result["source_pages"],
        )
    except Exception as e:
        raise HTTPException(500, str(e))

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"message": "Session cleared"}

@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(sessions)}
