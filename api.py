from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Request,
    HTTPException,
    UploadFile,
    File
)

from document_store import (
    list_documents,
    load_document_metadata,
    get_document_dir
)

from rag_engine import RAGEngine

from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from ingest import ingest_pdf

from fastapi.responses import FileResponse

from pydantic import BaseModel, Field
from typing import Literal

from openai import RateLimitError, APIError


MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

class AskRequest(BaseModel):

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    question: str = Field(
        min_length=1,
        max_length=4000
    )

    mode: Literal["standard", "precision"] = "standard"

    k: int = Field(
        default=8,
        ge=1,
        le=20
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing RAG engine...")

    app.state.engine = RAGEngine()

    print("RAG engine initialized successfully.")

    yield

    print("Shutting down RAG engine...")

    del app.state.engine


app = FastAPI(
    title="Document RAG API",
    description="Document question answering using retrieval-augmented generation",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health_check(request: Request):

    return {
        "status": "healthy",
        "engine_loaded": hasattr(request.app.state, "engine")
    }

@app.get("/documents")
def get_documents():

    documents = list_documents()

    return {
        "count": len(documents),
        "documents": documents
    }

@app.get("/documents/{document_id}")
def get_document(document_id: str):

    try:
        return load_document_metadata(document_id)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

@app.post("/documents")
def upload_document(
    request: Request,
    file: UploadFile = File(...)
):

    filename = Path(
        (file.filename or "").replace("\\", "/")
    ).name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are supported"
        )

    with TemporaryDirectory() as temp_dir:

        file_path = Path(temp_dir) / filename

        total_bytes = 0

        with open(file_path, "wb") as f:

            while block := file.file.read(1024 * 1024):

                total_bytes += len(block)

                if total_bytes > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 50 MB upload limit"
                    )

                f.write(block)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Validate the actual PDF contents
        try:

            with pymupdf.open(file_path) as doc:

                if not doc.is_pdf:
                    raise HTTPException(
                        status_code=415,
                        detail="Uploaded file is not a PDF"
                    )

                if doc.needs_pass:
                    raise HTTPException(
                        status_code=422,
                        detail="Password-protected PDFs are not supported"
                    )

        except pymupdf.FileDataError:
            raise HTTPException(
                status_code=422,
                detail="Invalid or corrupted PDF"
            )

        engine = request.app.state.engine

        try:

            metadata = ingest_pdf(
                str(file_path),
                engine.model
            )

        except ValueError as e:
            raise HTTPException(
                status_code=422,
                detail=str(e)
            )

        return metadata

@app.get("/documents/{document_id}/pdf")
def get_document_pdf(document_id: str):

    try:

        document_dir = get_document_dir(document_id)
        metadata = load_document_metadata(document_id)

        pdf_path = document_dir / "original.pdf"

        if not pdf_path.is_file():
            raise FileNotFoundError()

        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=metadata["filename"],
            content_disposition_type="inline"
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

@app.post("/ask")
def ask_question(request: Request, body: AskRequest):

    engine = request.app.state.engine

    try:

        return engine.ask(
            document_id=body.document_id,
            question=body.question,
            mode=body.mode,
            k=body.k
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="LLM rate limit exceeded. Please try again later."
        )

    except APIError:
        raise HTTPException(
            status_code=502,
            detail="LLM provider request failed."
        )