from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text

from .ingest import run_ingest_async
from .rag import answer_with_docs_async, setup_cache
from .utils import ENGINE


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_cache()
    yield
    await ENGINE.dispose()


app = FastAPI(title="Company Knowledge Assistant", lifespan=lifespan)

static_dir = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

_ingest_lock = asyncio.Lock()
_ingest_task: asyncio.Task | None = None
_ingest_last = {
    "status": "idle",      # idle | running | succeeded | failed
    "started_at": None,
    "finished_at": None,
    "stats": None,         # {"documents":..., "chunks":..., "removed":...}
    "error": None,
}


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Optional: limit the search to one folder under data/. Omit to search everything.
    category: Optional[Literal["announcements", "faqs", "guides", "handbooks", "policies"]] = None


@app.get("/")
async def root_page():
    return FileResponse(static_dir / "index.html")


@app.get("/health")
async def health():
    try:
        async with ENGINE.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse({"ok": False, "database": "unavailable"}, status_code=503)
    return {"ok": True}


async def _ingest_job():
    _ingest_last.update({"status": "running", "started_at": time.time(), "finished_at": None, "stats": None, "error": None})
    try:
        stats = await run_ingest_async()
        _ingest_last.update({"status": "succeeded", "finished_at": time.time(), "stats": stats})
    except Exception as e:
        _ingest_last.update({"status": "failed", "finished_at": time.time(), "error": str(e)})


@app.post("/ingest")
async def kick_off_ingest():
    global _ingest_task
    async with _ingest_lock:
        if _ingest_task and not _ingest_task.done():
            return JSONResponse({"ok": False, "message": "Ingestion already running"}, status_code=409)
        _ingest_task = asyncio.create_task(_ingest_job())
    return {"ok": True, "message": "Ingestion started"}


@app.get("/ingest/status")
async def ingest_status():
    return {"ok": True, **_ingest_last}


@app.post("/ask")
async def ask(q: Ask):
    start = time.perf_counter()
    answer, sources, contexts = await answer_with_docs_async(q.question, q.category)
    print(f"/ask took {time.perf_counter() - start:.2f}s")
    return {"answer": answer, "sources": sources, "contexts": contexts}
