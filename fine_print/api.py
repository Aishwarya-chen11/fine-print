"""Web API and page.   uvicorn fine_print.api:app"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import ask, build_agent
from .llm import from_env
from .retrieve import Index

log = logging.getLogger("fine_print")
PER_MINUTE = int(os.getenv("FINE_PRINT_PER_MINUTE", "10"))
PER_DAY = int(os.getenv("FINE_PRINT_PER_DAY", "300"))  # caps what a public demo can cost


class Limiter:
    """Small in-memory limiter: enough for one server, not for a fleet."""

    def __init__(self) -> None:
        self.recent: dict[str, deque] = defaultdict(deque)
        self.today: deque = deque()

    def allow(self, who: str, now: float) -> bool:
        mine = self.recent[who]
        while mine and now - mine[0] > 60:
            mine.popleft()
        while self.today and now - self.today[0] > 86_400:
            self.today.popleft()
        if len(mine) >= PER_MINUTE or len(self.today) >= PER_DAY:
            return False
        mine.append(now)
        self.today.append(now)
        return True


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.index = Index()
    llm = from_env()
    app.state.agent = build_agent(app.state.index, llm) if llm else None
    app.state.limiter = Limiter()
    yield


app = FastAPI(title="Fine Print", lifespan=lifespan)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "page.html")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "passages": len(app.state.index.passages), "mode": "answer" if app.state.agent else "search"}


@app.post("/ask")
def ask_question(body: Question, request: Request) -> dict:
    if not app.state.limiter.allow(request.client.host if request.client else "?", time.time()):
        raise HTTPException(429, "That's a lot of questions. Give it a minute and try again.")
    started = time.perf_counter()
    if app.state.agent is None:
        found = app.state.index.search(body.question, k=5)
        result = {"mode": "search", "known": True, "message": "", "dropped": 0,
                  "claims": [{"text": p.heading.split(" > ")[-1], "quote": p.text[:600], "cite": p.cite, "url": p.url} for p in found]}
    else:
        try:
            result = ask(app.state.agent, body.question)
        except Exception:
            log.exception("agent failed")
            raise HTTPException(502, "The AI model didn't respond. Try again in a moment.") from None
    # the question itself is never logged: people type private things here
    log.info("mode=%s known=%s dropped=%d ms=%d", result["mode"], result["known"], result["dropped"], (time.perf_counter() - started) * 1000)
    return result
