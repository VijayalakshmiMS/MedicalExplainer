"""Web API: serves the page and streams the progress and result of each question."""
import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, models
from .graph import build_graph, new_turn
from .pubmed import PubMedError

log = logging.getLogger(__name__)
graph = build_graph()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the models in the background so that the page opens at once.
    threading.Thread(target=models.warm_up, daemon=True).start()
    yield


app = FastAPI(title="MedExplain", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    level: Literal["plain", "clinical"] = "plain"
    thread_id: str = Field(min_length=8, max_length=64)   # one conversation


@app.get("/api/status")
def status() -> dict:
    settings = config.llm_settings()
    return {"provider": settings.provider, "model": settings.model}


@app.post("/api/ask")
def ask(body: Ask) -> StreamingResponse:
    return StreamingResponse(_events(body), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _events(body: Ask):
    """Server-sent events: 'progress' while the graph runs, then one 'result' or 'error'."""
    def event(kind: str, data: dict) -> str:
        return f"event: {kind}\ndata: {json.dumps(data)}\n\n"

    try:
        run = {"configurable": {"thread_id": body.thread_id}}
        for mode, chunk in graph.stream(new_turn(body.question.strip(), body.level), run,
                                        stream_mode=["custom", "updates"]):
            if mode == "custom":
                yield event("progress", chunk)
            else:
                for update in chunk.values():
                    if update and update.get("result"):
                        yield event("result", update["result"])
    except PubMedError as error:
        yield event("error", {"message": f"{error} Please try again in a moment."})
    except Exception:
        log.exception("Question failed")
        yield event("error", {"message": "Something went wrong on the server. Its log has the details."})


class FreshFiles(StaticFiles):
    """Make the browser check for a newer file each time, so that edits show up at once."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", FreshFiles(directory=config.ROOT / "web", html=True), name="web")
