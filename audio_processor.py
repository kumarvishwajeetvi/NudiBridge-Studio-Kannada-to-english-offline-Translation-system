"""
Voice / Audio Processing for Kannada <-> English Translator.

Supports:
  - Converting recorded mic audio or uploaded files (.wav, .mp3, .ogg, .webm, .m4a, .flac)
    to 16 kHz mono 16-bit PCM WAV via PyAV (no system ffmpeg binary required).
  - Speech-to-Text (STT / ASR):
      1. ElevenLabs Scribe (scribe_v2 / scribe_v1, Online)
      2. Bhashini ASR (Online)
      3. Google Speech Recognition (Online)
      4. Local Whisper (faster-whisper INT8, Offline Backup)
  - Text-to-Speech (TTS):
      1. ElevenLabs TTS (eleven_v3 / eleven_multilingual_v2, Online)
      2. Bhashini TTS (Online)
      3. Google TTS (gTTS, Online)
      (Frontend falls back to browser speechSynthesis when completely offline.)
"""

from __future__ import annotations

import io
import json
import os
import threading
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np
import requests
import speech_recognition as sr

APP_DIR = Path(__file__).resolve().parent
ELEVENLABS_CONFIG_PATH = APP_DIR / ".elevenlabs_config.json"
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"
DEFAULT_ELEVENLABS_VOICE_ID = "CwhRBWXzGAHq8TQ4Fs17"  # Roger


class ElevenLabsEngine:
    """Online Speech-to-Text (Scribe) and Text-to-Speech (eleven_v3) via ElevenLabs API."""

    def __init__(self, config_path: Path = ELEVENLABS_CONFIG_PATH):
        self.config_path = config_path
        self._lock = threading.Lock()
        self._cached_voices: list[dict[str, str]] | None = None

    def _load_config(self) -> dict[str, str]:
        cfg = {
            "api_key": os.environ.get("ELEVENLABS_API_KEY", "").strip(),
            "voice_id": os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or DEFAULT_ELEVENLABS_VOICE_ID,
        }
        if self.config_path.exists():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                if saved.get("api_key"):
                    cfg["api_key"] = str(saved["api_key"]).strip()
                if saved.get("voice_id"):
                    cfg["voice_id"] = str(saved["voice_id"]).strip()
            except Exception:
                pass
        return cfg

    def save_config(self, api_key: str, voice_id: str = "") -> dict[str, Any]:
        current = self._load_config()
        payload = {
            "api_key": api_key.strip(),
            "voice_id": (voice_id.strip() or current["voice_id"] or DEFAULT_ELEVENLABS_VOICE_ID),
        }
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with self._lock:
            self._cached_voices = None
        return self.status()

    def clear_config(self) -> dict[str, Any]:
        if self.config_path.exists():
            self.config_path.unlink()
        with self._lock:
            self._cached_voices = None
        return self.status()

    def is_configured(self) -> bool:
        return bool(self._load_config()["api_key"])

    @staticmethod
    def _mask(secret: str) -> str:
        if not secret:
            return ""
        if len(secret) <= 8:
            return "*" * len(secret)
        return f"{secret[:5]}...{secret[-4:]}"

    def status(self) -> dict[str, Any]:
        cfg = self._load_config()
        key = cfg["api_key"]
        return {
            "online_only": True,
            "configured": bool(key),
            "key_masked": self._mask(key),
            "voice_id": cfg["voice_id"],
        }

    def list_voices(self) -> list[dict[str, str]]:
        with self._lock:
            if self._cached_voices is not None:
                return self._cached_voices

        cfg = self._load_config()
        if not cfg["api_key"]:
            return []

        resp = requests.get(
            f"{ELEVENLABS_BASE_URL}/voices",
            headers={"xi-api-key": cfg["api_key"]},
            timeout=15,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"ElevenLabs voices error ({resp.status_code}): {resp.text[:250]}")

        voices = [
            {"voice_id": v["voice_id"], "name": v.get("name", v["voice_id"])}
            for v in resp.json().get("voices", [])
            if v.get("voice_id")
        ]
        with self._lock:
            self._cached_voices = voices
        return voices

    def test_connection(self) -> dict[str, Any]:
        with self._lock:
            self._cached_voices = None
        voices = self.list_voices()
        cfg = self._load_config()
        return {
            "ok": True,
            "voices_count": len(voices),
            "default_voice_id": cfg["voice_id"],
            "voices": voices[:12],
        }

    def transcribe_audio(self, wav_16k_bytes: bytes, language: str = "auto") -> tuple[str, str]:
        cfg = self._load_config()
        if not cfg["api_key"]:
            raise RuntimeError("ElevenLabs API key is not configured.")

        headers = {"xi-api-key": cfg["api_key"]}
        last_err = ""

        for model_id in ("scribe_v2", "scribe_v1"):
            form_data: dict[str, str] = {"model_id": model_id}
            if language in ("kn", "en"):
                form_data["language_code"] = language

            try:
                resp = requests.post(
                    f"{ELEVENLABS_BASE_URL}/speech-to-text",
                    headers=headers,
                    data=form_data,
                    files={"file": ("audio.wav", wav_16k_bytes, "audio/wav")},
                    timeout=35,
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"ElevenLabs STT connection failed: {exc}") from exc

            if resp.status_code == 200:
                payload = resp.json()
                text = str(payload.get("text") or "").strip()
                detected = str(payload.get("language_code") or language or "auto")
                return text, detected
            last_err = f"{resp.status_code}: {resp.text[:250]}"

        raise RuntimeError(f"ElevenLabs STT error ({last_err})")

    def synthesize_speech(self, text: str, voice_id: str = "") -> tuple[bytes, str]:
        cfg = self._load_config()
        if not cfg["api_key"]:
            raise RuntimeError("ElevenLabs API key is not configured.")

        target_voice = (voice_id or cfg["voice_id"] or DEFAULT_ELEVENLABS_VOICE_ID).strip()
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": cfg["api_key"],
        }

        last_err = ""
        # eleven_v3 supports Kannada + 70+ languages; fallback to eleven_multilingual_v2
        for model_id in ("eleven_v3", "eleven_multilingual_v2"):
            payload = {
                "text": text,
                "model_id": model_id,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            }
            try:
                resp = requests.post(
                    f"{ELEVENLABS_BASE_URL}/text-to-speech/{target_voice}",
                    headers=headers,
                    json=payload,
                    timeout=35,
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"ElevenLabs TTS connection failed: {exc}") from exc

            if resp.status_code == 200 and resp.content:
                return resp.content, f"ElevenLabs TTS ({model_id})"
            last_err = f"{resp.status_code}: {resp.text[:250]}"

        raise RuntimeError(f"ElevenLabs TTS error ({last_err})")


class LocalWhisperEngine:
    """Offline Speech-to-Text backup using faster-whisper (CTranslate2 INT8)."""

    def __init__(self, model_size: str = "tiny"):
        self.model_size = model_size
        self._lock = threading.Lock()
        self._model = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    local_files_only=True,
                )
            except Exception:
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                )

    def transcribe_audio(self, wav_16k_bytes: bytes, language: str = "auto") -> tuple[str, str]:
        self.ensure_loaded()
        assert self._model is not None
        with wave.open(io.BytesIO(wav_16k_bytes), "rb") as wf:
            pcm_bytes = wf.readframes(wf.getnframes())
        audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        lang_arg = language if language in ("kn", "en") else None
        segments, info = self._model.transcribe(
            audio_f32,
            language=lang_arg,
            beam_size=3,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = getattr(info, "language", None) or language or "auto"
        return text, str(detected)


def normalize_to_16k_mono_wav(audio_bytes: bytes) -> tuple[bytes, float]:
    """
    Decode any audio container/codec using PyAV and resample to 16 kHz mono PCM16 WAV.
    Returns (wav_bytes, duration_seconds).
    """
    if not audio_bytes:
        raise ValueError("Audio input is empty.")

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(audio_bytes)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio track found in uploaded file.")

        for frame in container.decode(audio_stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                if rf is not None:
                    chunks.append(rf.to_ndarray().reshape(-1))

        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                if rf is not None:
                    chunks.append(rf.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Could not decode any audio samples from the recording/file.")

    pcm = np.concatenate(chunks).astype(np.int16, copy=False)
    duration_sec = round(len(pcm) / 16000.0, 2)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())

    return out_buf.getvalue(), duration_sec


def _recognize_google_wav(wav_bytes: bytes, locale: str) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio_data = recognizer.record(source)
    return recognizer.recognize_google(audio_data, language=locale).strip()


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "recording.wav",
    language: str = "auto",
    asr_engine: str = "auto",
    elevenlabs_engine: ElevenLabsEngine | None = None,
    bhashini_engine: Any = None,
    local_whisper_engine: LocalWhisperEngine | None = None,
    allow_local_fallback: bool = True,
) -> dict[str, Any]:
    """
    Transcribe spoken Kannada or English audio into text.
    In 'auto' mode: prefers ElevenLabs Scribe -> Bhashini -> Google Speech -> Local Whisper (offline backup).
    """
    wav_16k, duration_sec = normalize_to_16k_mono_wav(audio_bytes)
    if duration_sec < 0.2:
        raise ValueError("Recording is too short. Please speak for at least 1 second.")

    def _run_local_whisper(reason: str | None = None) -> dict[str, Any]:
        if local_whisper_engine is None:
            raise RuntimeError("Local Whisper backup engine is unavailable.")
        text, detected = local_whisper_engine.transcribe_audio(wav_16k, language=language)
        return {
            "text": text,
            "duration_sec": duration_sec,
            "asr_engine": (
                "Local Whisper INT8 (Offline Backup)"
                if reason
                else "Local Whisper INT8 (Offline)"
            ),
            "language": detected,
            "filename": filename,
            "fallback_used": bool(reason),
            "fallback_reason": reason,
        }

    def _run_google() -> tuple[str, str]:
        try:
            if language == "kn":
                return _recognize_google_wav(wav_16k, "kn-IN"), "kn"
            if language == "en":
                return _recognize_google_wav(wav_16k, "en-IN"), "en"
            try:
                return _recognize_google_wav(wav_16k, "kn-IN"), "kn"
            except sr.UnknownValueError:
                return _recognize_google_wav(wav_16k, "en-IN"), "en"
        except sr.UnknownValueError:
            return "", language

    if asr_engine == "local":
        return _run_local_whisper()

    if asr_engine == "elevenlabs":
        if elevenlabs_engine is None or not elevenlabs_engine.is_configured():
            if allow_local_fallback and local_whisper_engine is not None:
                return _run_local_whisper("ElevenLabs key not configured")
            raise RuntimeError("ElevenLabs API key is not configured.")
        try:
            text, detected = elevenlabs_engine.transcribe_audio(wav_16k, language=language)
            return {
                "text": text,
                "duration_sec": duration_sec,
                "asr_engine": "ElevenLabs Scribe (Online)",
                "language": detected,
                "filename": filename,
                "fallback_used": False,
            }
        except Exception as exc:
            if allow_local_fallback and local_whisper_engine is not None:
                return _run_local_whisper(f"ElevenLabs unavailable: {exc}")
            raise

    if asr_engine == "bhashini":
        if bhashini_engine is None or not bhashini_engine.is_configured():
            if allow_local_fallback and local_whisper_engine is not None:
                return _run_local_whisper("Bhashini not configured")
            raise RuntimeError("Bhashini credentials are not configured.")
        try:
            lang_code = "kn" if language in ("kn", "auto") else "en"
            text = bhashini_engine.transcribe_audio(wav_16k, lang=lang_code)
            return {
                "text": text,
                "duration_sec": duration_sec,
                "asr_engine": "Bhashini ASR (Online)",
                "language": lang_code,
                "filename": filename,
                "fallback_used": False,
            }
        except Exception as exc:
            if allow_local_fallback and local_whisper_engine is not None:
                return _run_local_whisper(f"Bhashini unavailable: {exc}")
            raise

    if asr_engine == "google":
        try:
            text, detected = _run_google()
            return {
                "text": text,
                "duration_sec": duration_sec,
                "asr_engine": "Google Speech ASR (Online)",
                "language": detected,
                "filename": filename,
                "fallback_used": False,
            }
        except Exception as exc:
            if allow_local_fallback and local_whisper_engine is not None:
                return _run_local_whisper(f"Google Speech unavailable: {exc}")
            raise

    # Auto mode: ElevenLabs -> Bhashini -> Google Speech -> Local Whisper offline backup
    errors: list[str] = []
    if elevenlabs_engine is not None and elevenlabs_engine.is_configured():
        try:
            text, detected = elevenlabs_engine.transcribe_audio(wav_16k, language=language)
            return {
                "text": text,
                "duration_sec": duration_sec,
                "asr_engine": "ElevenLabs Scribe (Online)",
                "language": detected,
                "filename": filename,
                "fallback_used": False,
            }
        except Exception as exc:
            errors.append(f"ElevenLabs: {exc}")

    if bhashini_engine is not None and bhashini_engine.is_configured():
        try:
            lang_code = "kn" if language in ("kn", "auto") else "en"
            text = bhashini_engine.transcribe_audio(wav_16k, lang=lang_code)
            return {
                "text": text,
                "duration_sec": duration_sec,
                "asr_engine": "Bhashini ASR (Online)",
                "language": lang_code,
                "filename": filename,
                "fallback_used": False,
            }
        except Exception as exc:
            errors.append(f"Bhashini: {exc}")

    try:
        text, detected = _run_google()
        return {
            "text": text,
            "duration_sec": duration_sec,
            "asr_engine": "Google Speech ASR (Online)",
            "language": detected,
            "filename": filename,
            "fallback_used": bool(errors),
            "fallback_reason": "; ".join(errors) if errors else None,
        }
    except Exception as exc:
        errors.append(f"Google: {exc}")

    if allow_local_fallback and local_whisper_engine is not None:
        return _run_local_whisper("; ".join(errors) if errors else "Offline mode")

    raise RuntimeError("; ".join(errors) or "All ASR engines failed.")


def synthesize_tts_audio(
    text: str,
    lang: str = "kn",
    tts_engine: str = "auto",
    elevenlabs_engine: ElevenLabsEngine | None = None,
    bhashini_engine: Any = None,
) -> tuple[bytes, str, str]:
    """
    Generate spoken audio bytes for Kannada ('kn') or English ('en').
    Priority in 'auto': ElevenLabs TTS -> Bhashini TTS (if configured) -> Google TTS (gTTS).
    Returns (audio_bytes, media_type, engine_label).
    """
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Text for speech synthesis is empty.")

    lang_code = "kn" if lang == "kn" else "en"
    errors: list[str] = []

    if tts_engine in ("auto", "elevenlabs") and elevenlabs_engine is not None and elevenlabs_engine.is_configured():
        try:
            mp3_bytes, label = elevenlabs_engine.synthesize_speech(cleaned[:2500])
            return mp3_bytes, "audio/mpeg", label
        except Exception as exc:
            if tts_engine == "elevenlabs":
                # Fall through to gTTS backup only in auto or if fallback is helpful
                errors.append(f"ElevenLabs: {exc}")
            else:
                errors.append(f"ElevenLabs: {exc}")

    if tts_engine in ("auto", "bhashini") and bhashini_engine is not None and bhashini_engine.is_configured():
        try:
            wav_bytes = bhashini_engine.synthesize_speech(cleaned[:1200], lang=lang_code)
            return wav_bytes, "audio/wav", "Bhashini TTS (Online)"
        except Exception as exc:
            errors.append(f"Bhashini: {exc}")

    from gtts import gTTS

    try:
        buf = io.BytesIO()
        tts = gTTS(text=cleaned[:2500], lang=lang_code)
        tts.write_to_fp(buf)
        suffix = " (Backup)" if errors else ""
        return buf.getvalue(), "audio/mpeg", f"Google TTS{suffix}"
    except Exception as exc:
        errors.append(f"gTTS: {exc}")
        raise RuntimeError("; ".join(errors)) from exc
