"""
NudiBridge Studio — Kannada <-> English Full-Sentence Translator Web App.

Supports:
  - Text, Image (OCR), and PDF (digital + scanned OCR) inputs
  - Bidirectional full-sentence translation via Meta NLLB-200 INT8 (CTranslate2)
    and optional fast online translation (deep-translator)
  - Interactive word dictionary lookup using the local Alar dictionary repo

Run:
  ./.venv/bin/python app.py
"""

from __future__ import annotations

import argparse
import socket
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_processor import (
    ElevenLabsEngine,
    LocalWhisperEngine,
    synthesize_tts_audio,
    transcribe_audio_bytes,
)
from document_processor import (
    NvidiaOcrEngine,
    extract_text_from_image_bytes,
    extract_text_from_pdf_bytes,
    get_ocr_status,
)
from translator_engine import TranslationService

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="NudiBridge Studio — Kannada ↔ English Translator",
    version="1.0.0",
)
service = TranslationService()
elevenlabs_engine = ElevenLabsEngine()
local_whisper_engine = LocalWhisperEngine()
nvidia_ocr_engine = NvidiaOcrEngine()

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    direction: str = Field(default="auto", pattern="^(auto|kn-en|en-kn)$")
    engine: str = Field(default="nllb", pattern="^(nllb|bhashini|online)$")


class BhashiniConfigRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    ulca_api_key: str = Field(..., min_length=1)
    inference_api_key: str = Field(default="")
    pipeline_id: str = Field(default="64392f96daac500b55c543cd")


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    lang: str = Field(default="kn", pattern="^(kn|en)$")
    engine: str = Field(default="auto", pattern="^(auto|elevenlabs|bhashini|google)$")


class ElevenLabsConfigRequest(BaseModel):
    api_key: str = Field(..., min_length=1)
    voice_id: str = Field(default="")


class NvidiaConfigRequest(BaseModel):
    api_key: str = Field(..., min_length=1)
    model: str = Field(default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")


@app.get("/")
def serve_home():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "nllb": service.nllb.status(),
        "bhashini": service.bhashini.status(),
        "elevenlabs": elevenlabs_engine.status(),
        "local_whisper": {"loaded": local_whisper_engine.is_loaded(), "model": local_whisper_engine.model_size},
        "nvidia_ocr": nvidia_ocr_engine.status(),
        "ocr": get_ocr_status(),
        "dictionary": {
            "available": service.dictionary.is_available(),
            "loaded": service.dictionary.kn_en is not None,
        },
    }


@app.post("/api/bhashini/config")
def save_bhashini_config(req: BhashiniConfigRequest):
    return {
        "ok": True,
        "bhashini": service.bhashini.save_credentials(
            user_id=req.user_id,
            ulca_api_key=req.ulca_api_key,
            inference_api_key=req.inference_api_key,
            pipeline_id=req.pipeline_id,
        ),
    }


@app.delete("/api/bhashini/config")
def delete_bhashini_config():
    return {"ok": True, "bhashini": service.bhashini.clear_credentials()}


@app.post("/api/bhashini/test")
def test_bhashini():
    try:
        return service.bhashini.test_connection()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/elevenlabs/config")
def save_elevenlabs_config(req: ElevenLabsConfigRequest):
    return {
        "ok": True,
        "elevenlabs": elevenlabs_engine.save_config(req.api_key, req.voice_id),
    }


@app.delete("/api/elevenlabs/config")
def delete_elevenlabs_config():
    return {"ok": True, "elevenlabs": elevenlabs_engine.clear_config()}


@app.post("/api/elevenlabs/test")
def test_elevenlabs():
    try:
        return elevenlabs_engine.test_connection()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/nvidia/config")
def save_nvidia_config(req: NvidiaConfigRequest):
    return {"ok": True, "nvidia_ocr": nvidia_ocr_engine.save_config(req.api_key, req.model)}


@app.delete("/api/nvidia/config")
def delete_nvidia_config():
    return {"ok": True, "nvidia_ocr": nvidia_ocr_engine.clear_config()}


@app.post("/api/nvidia/test")
def test_nvidia():
    try:
        return nvidia_ocr_engine.test_connection()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/model/preload")
def preload_model():
    try:
        service.nllb.ensure_loaded()
        return {"ok": True, "nllb": service.nllb.status()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load NLLB model: {exc}")


@app.post("/api/translate")
def translate_text(req: TranslateRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Please enter text to translate.")
    try:
        return service.translate(req.text, direction=req.direction, engine=req.engine)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/extract-image")
async def extract_image(
    file: UploadFile = File(...),
    enhance: bool = Form(True),
    ocr_engine: str = Form("auto"),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        result = extract_text_from_image_bytes(
            data,
            enhance=enhance,
            ocr_engine=ocr_engine,
            nvidia_engine=nvidia_ocr_engine,
        )
        result["filename"] = file.filename or "image"
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image OCR failed: {exc}")


@app.post("/api/extract-pdf")
async def extract_pdf(
    file: UploadFile = File(...),
    force_ocr: bool = Form(False),
    max_pages: int = Form(25),
    ocr_engine: str = Form("auto"),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    try:
        result = extract_text_from_pdf_bytes(
            data,
            force_ocr=force_ocr,
            max_pages=max_pages,
            ocr_engine=ocr_engine,
            nvidia_engine=nvidia_ocr_engine,
        )
        result["filename"] = file.filename or "document.pdf"
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {exc}")


@app.post("/api/extract-audio")
async def extract_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    asr_engine: str = Form("elevenlabs"),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
    try:
        return transcribe_audio_bytes(
            data,
            filename=file.filename or "recording.wav",
            language=language,
            asr_engine=asr_engine,
            elevenlabs_engine=elevenlabs_engine,
            bhashini_engine=service.bhashini,
            local_whisper_engine=local_whisper_engine,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice transcription failed: {exc}")


@app.post("/api/voice-translate")
async def voice_to_translate(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    direction: str = Form("auto"),
    asr_engine: str = Form("elevenlabs"),
):
    """
    End-to-end voice pipeline:
      1. Transcribe input audio via ElevenLabs Scribe (with automatic Local Whisper offline backup).
      2. Translate the transcribed text on-device using local NLLB-200 INT8.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
    try:
        stt_result = transcribe_audio_bytes(
            data,
            filename=file.filename or "recording.wav",
            language=language,
            asr_engine=asr_engine,
            elevenlabs_engine=elevenlabs_engine,
            bhashini_engine=service.bhashini,
            local_whisper_engine=local_whisper_engine,
        )
        transcript = stt_result.get("text", "").strip()
        translation = (
            service.translate(transcript, direction=direction, engine="nllb")
            if transcript
            else None
        )
        return {
            "transcript": transcript,
            "stt": stt_result,
            "translation": translation,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice-to-translate failed: {exc}")


@app.post("/api/tts")
def text_to_speech(req: TtsRequest):
    try:
        audio_bytes, media_type, engine_label = synthesize_tts_audio(
            req.text,
            lang=req.lang,
            tts_engine=req.engine,
            elevenlabs_engine=elevenlabs_engine,
            bhashini_engine=service.bhashini,
        )
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"X-TTS-Engine": engine_label},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice synthesis failed: {exc}")


@app.get("/api/dict/lookup")
def dict_lookup(word: str = Query(..., min_length=1, max_length=120)):
    return service.dictionary.lookup(word)


def _find_free_port(preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def main():
    parser = argparse.ArgumentParser(description="Run NudiBridge Kannada-English Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="Port (0 = auto starting from 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    port = args.port if args.port > 0 else _find_free_port(8000)
    url = f"http://{args.host}:{port}"

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"\n  NudiBridge Studio running at: {url}\n")
    import uvicorn

    uvicorn.run(app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
