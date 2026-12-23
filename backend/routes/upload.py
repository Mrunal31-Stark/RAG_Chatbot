"""User document upload route for chunking and embedding generation."""

from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

from utils.accounts import get_session_user
from utils.chunking import chunk_text
from utils.embeddings import get_embeddings
from utils.runtime_store import EVERYONE, HR_ONLY, PRIVATE, save_files


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Upload"])

ALLOWED_TEXT_EXTENSIONS = {".txt", ".md"}
ALLOWED_PDF_EXTENSIONS = {".pdf"}
MAX_FILES = 10
MAX_FILE_BYTES = 20 * 1024 * 1024


class FileResult(BaseModel):
    """Indexing result for one uploaded file."""

    fileName: str
    chunksAdded: int
    error: str | None = None


class UploadResponse(BaseModel):
    """Response payload for upload processing."""

    message: str
    chunksAdded: int
    files: list[FileResult]


def _extract_text(upload: UploadFile, raw_bytes: bytes) -> str:
    filename = upload.filename or ""
    extension = Path(filename).suffix.lower()
    content_type = (upload.content_type or "").lower()

    if extension in ALLOWED_PDF_EXTENSIONS or content_type == "application/pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(page for page in pages if page.strip())

    if extension in ALLOWED_TEXT_EXTENSIONS or content_type.startswith("text/"):
        return raw_bytes.decode("utf-8", errors="ignore")

    raise HTTPException(status_code=400, detail="only PDF and text files are supported.")


def _clean_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def _index_file(upload: UploadFile) -> list[dict[str, object]]:
    """Extract, chunk, and embed one file. Raises HTTPException if it can't be indexed."""
    raw_bytes = upload.file.read(MAX_FILE_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        text = _extract_text(upload, raw_bytes)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - parsing depends on file contents
        logger.error("Failed to extract uploaded document text: %s", exc)
        raise HTTPException(status_code=400, detail="failed to process uploaded file.") from exc

    chunks = chunk_text(_clean_text(text))
    if not chunks:
        raise HTTPException(status_code=400, detail="uploaded file contains no readable text.")

    vectors = get_embeddings(chunks)
    if not vectors:
        raise HTTPException(
            status_code=502, detail="embedding generation failed for uploaded document."
        )

    return [
        {"content": chunk, "vector": vector}
        for chunk, vector in zip(chunks, vectors)
    ]


@router.post("/api/upload", response_model=UploadResponse)
def upload_documents(
    files: list[UploadFile] = File(...),
    sessionId: str = Form(...),
    audience: Literal["private", "hr", "everyone"] = Form(PRIVATE),
) -> UploadResponse:
    """Index one or more files. A file that fails does not stop the others.

    Only HR may share files, with other HR users or with everyone who is signed in.
    """
    session_id = sessionId.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="sessionId is required.")

    user = get_session_user(session_id)
    if user is None:
        raise HTTPException(status_code=401, detail="please log in again.")
    if audience in (HR_ONLY, EVERYONE) and not user.is_hr:
        raise HTTPException(status_code=403, detail="only HR can share files.")

    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"upload at most {MAX_FILES} files at once.")

    indexed: dict[str, list[dict[str, object]]] = {}
    results: list[FileResult] = []
    failures: list[HTTPException] = []
    for upload in files:
        file_name = Path(upload.filename or "").name or "untitled"
        try:
            if file_name in indexed:
                raise HTTPException(status_code=400, detail="duplicate file name in this upload.")
            indexed[file_name] = _index_file(upload)
        except HTTPException as exc:
            failures.append(exc)
            results.append(FileResult(fileName=file_name, chunksAdded=0, error=str(exc.detail)))
        else:
            results.append(FileResult(fileName=file_name, chunksAdded=len(indexed[file_name])))

    if not indexed:
        raise HTTPException(
            status_code=failures[0].status_code,
            detail="; ".join(f"{r.fileName}: {r.error}" for r in results),
        )

    save_files(user, audience, indexed)
    chunks_added = sum(len(chunks) for chunks in indexed.values())
    logger.info("Indexed %s chunks from %s file(s).", chunks_added, len(indexed))

    return UploadResponse(
        message=f"Indexed {len(indexed)} of {len(files)} file(s).",
        chunksAdded=chunks_added,
        files=results,
    )
