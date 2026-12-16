import io
import os
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from gtts import gTTS
from pydantic import BaseModel, Field

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pipeline import has_live_credentials, run_followup, run_research_pipeline

app = FastAPI(
    title="ARGUS AI | Multiverse Intelligence System",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=500)


class FollowupRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=500)
    report: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=1000)


class AudioRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "argus-ai",
        "live_credentials": has_live_credentials(),
    }


@app.post("/api/research")
def execute_research(payload: ResearchRequest):
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic must not be empty.")

    start = time.time()
    result = run_research_pipeline(topic)
    runtime_seconds = round(time.time() - start, 2)

    return {
        "topic": topic,
        "runtime_seconds": runtime_seconds,
        "mode": result.get("mode", "demo"),
        "report": result.get("report", ""),
        "search_result": result.get("search_result", ""),
        "scraped_content": result.get("scraped_content", ""),
        "feedback": result.get("feedback", ""),
        "diagram": result.get("diagram", ""),
    }


@app.post("/api/chat")
def chat_followup(payload: FollowupRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    return run_followup(payload.topic.strip(), payload.report, question)


@app.post("/api/audio")
def generate_audio(payload: AudioRequest):
    clean_text = payload.text.replace("#", "").replace("*", "").replace("`", "").strip()[:300]
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")

    try:
        tts = gTTS(text=clean_text, lang="en")
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return StreamingResponse(fp, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Audio synthesis unavailable: {str(exc)}")


@app.get("/")
def serve_root():
    index_path = Path(ROOT_DIR) / "public" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "ARGUS AI API is running. Open /api/health for status."}
