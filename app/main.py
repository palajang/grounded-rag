"""The HTTP API. Interactive docs are at /docs."""

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.answer import Answer
from app.config import get_settings
from app.llm import LLMError
from app.parsers import SUPPORTED
from app.services import Services


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class SearchRequest(Question):
    mode: Literal["dense", "bm25", "hybrid", "hybrid+rerank"] = "hybrid+rerank"
    top_k: int = Field(default=5, ge=1, le=20)


def create_app(make_services=lambda: Services(get_settings())) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = make_services()
        app.state.services.sync()  # index the docs folder at startup
        app.state.services.warm_up()
        yield
        app.state.services.close()

    app = FastAPI(title="Grounded RAG", lifespan=lifespan)

    def services(request: Request) -> Services:
        return request.app.state.services

    @app.exception_handler(LLMError)
    async def llm_down(_: Request, error: LLMError):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "documents": len(services(request).store.documents())}

    @app.get("/documents")
    def list_documents(request: Request):
        docs = services(request).store.documents()
        return [{"doc": d, "chunks": info["chunks"]} for d, info in sorted(docs.items())]

    @app.post("/documents", status_code=201)
    def upload(request: Request, file: UploadFile):
        s = services(request)
        # Keep only the file name: "../../etc/x.md" must not escape the folder.
        name = re.split(r"[\\/]", file.filename or "")[-1]
        name = re.sub(r"[^\w.\- ()]", "_", name).lstrip(".~")
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"Supported types: {', '.join(sorted(SUPPORTED))}")
        limit = s.settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File is larger than {s.settings.max_upload_mb} MB")
        target = s.settings.docs_dir / name
        previous = target.read_bytes() if target.exists() else None
        target.write_bytes(data)
        report = s.sync()
        if name in report["failed"]:  # put things back the way they were
            target.unlink() if previous is None else target.write_bytes(previous)
            raise HTTPException(422, f"Could not read {name}: {report['failed'][name]}")
        return {"doc": name, "chunks": report["indexed"].get(name), "report": report}

    @app.post("/sync")
    def sync_folder(request: Request):
        return services(request).sync()

    @app.post("/search")
    def search(request: Request, body: SearchRequest):
        hits = services(request).retriever.search(body.question, body.mode, body.top_k)
        return [
            {"score": h.score, "location": h.chunk.location, "text": h.chunk.text}
            for h in hits
        ]

    @app.post("/ask")
    def ask(request: Request, body: Question) -> Answer:
        return services(request).answerer.ask(body.question)

    return app


app = create_app()
