"""End-to-end tests for NudiBridge Studio (Text, Image OCR, Digital & Scanned PDF, Dict, HTTP API)."""

from __future__ import annotations

import io
import math
import socket
import struct
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import pymupdf
import requests
import uvicorn
from PIL import Image, ImageDraw, ImageFont

from app import app
from audio_processor import (
    ElevenLabsEngine,
    LocalWhisperEngine,
    normalize_to_16k_mono_wav,
    synthesize_tts_audio,
    transcribe_audio_bytes,
)
from document_processor import (
    NvidiaOcrEngine,
    extract_text_from_image_bytes,
    extract_text_from_pdf_bytes,
    get_ocr_status,
)
from translator_engine import (
    BhashiniEngine,
    TranslationService,
    detect_direction,
    split_into_sentences,
)


def _make_sample_image_bytes(text: str, font_path: str, size=(1200, 260)) -> bytes:
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 42)
    draw.text((40, 80), text, fill=(10, 10, 10), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_digital_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 80), text, fontsize=14)
    return doc.tobytes()


def _make_scanned_pdf_bytes(image_bytes: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(30, 60, 560, 200), stream=image_bytes)
    return doc.tobytes()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestNudiBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = TranslationService()

    def test_language_detection_and_sentence_splitting(self):
        self.assertEqual(detect_direction("ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"), "kn-en")
        self.assertEqual(detect_direction("Hello Dr. Rao. How is Bengaluru today?"), "en-kn")
        sents = split_into_sentences("Dr. Rao went to Mysuru. It was raining! Did he take an umbrella?")
        self.assertEqual(len(sents), 3)

    def test_nllb_sentence_translation_both_directions(self):
        kn = "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ? ಇಂದು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ."
        res_kn = self.svc.translate(kn, direction="auto", engine="nllb")
        self.assertEqual(res_kn["detected_direction"], "kn-en")
        self.assertEqual(len(res_kn["pairs"]), 2)
        self.assertTrue(len(res_kn["translated_text"]) > 10)

        en = "Good morning! Today we are learning how to translate full sentences into Kannada."
        res_en = self.svc.translate(en, direction="auto", engine="nllb")
        self.assertEqual(res_en["detected_direction"], "en-kn")
        self.assertEqual(len(res_en["pairs"]), 2)
        self.assertRegex(res_en["translated_text"], r"[\u0C80-\u0CFF]")

    def test_image_ocr_kannada_and_english(self):
        status = get_ocr_status()
        self.assertTrue(status["tesseract_available"])
        self.assertTrue(status["kan_available"])

        en_img = _make_sample_image_bytes(
            "Good morning! Welcome to Bengaluru.",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
        en_ocr = extract_text_from_image_bytes(en_img, enhance=True)
        self.assertIn("Bengaluru", en_ocr["text"])

        kn_img = _make_sample_image_bytes(
            "ನಮಸ್ಕಾರ ಕರ್ನಾಟಕ",
            "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf",
        )
        kn_ocr = extract_text_from_image_bytes(kn_img, enhance=True)
        self.assertRegex(kn_ocr["text"], r"[\u0C80-\u0CFF]")

    def test_digital_and_scanned_pdf(self):
        digital_pdf = _make_digital_pdf_bytes(
            "Welcome to NudiBridge Studio. This PDF contains selectable English sentences."
        )
        res_dig = extract_text_from_pdf_bytes(digital_pdf)
        self.assertEqual(res_dig["digital_pages"], 1)
        self.assertEqual(res_dig["ocr_pages"], 0)
        self.assertIn("NudiBridge Studio", res_dig["text"])

        img_bytes = _make_sample_image_bytes(
            "Hello from a scanned PDF page.",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
        scanned_pdf = _make_scanned_pdf_bytes(img_bytes)
        res_scan = extract_text_from_pdf_bytes(scanned_pdf)
        self.assertEqual(res_scan["ocr_pages"], 1)
        self.assertIn("scanned PDF", res_scan["text"])

    def test_alar_dictionary_lookup(self):
        if not self.svc.dictionary.is_available():
            self.skipTest("alar.yml not present")
        kn_res = self.svc.dictionary.lookup("ನಮಸ್ಕಾರ")
        self.assertTrue(kn_res["found"])
        en_res = self.svc.dictionary.lookup("water")
        self.assertTrue(en_res["found"])

    def test_audio_normalization_to_16k_mono(self):
        # Generate 0.5s stereo 44.1kHz WAV and verify PyAV normalizes to 16kHz mono PCM16
        buf = io.BytesIO()
        sample_rate = 44100
        n_frames = int(sample_rate * 0.5)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(n_frames):
                val = int(10000 * math.sin(2 * math.pi * 440 * i / sample_rate))
                frames.extend(struct.pack("<hh", val, val))
            wf.writeframes(bytes(frames))

        wav_16k, duration = normalize_to_16k_mono_wav(buf.getvalue())
        self.assertAlmostEqual(duration, 0.5, delta=0.05)
        with wave.open(io.BytesIO(wav_16k), "rb") as out_wf:
            self.assertEqual(out_wf.getnchannels(), 1)
            self.assertEqual(out_wf.getframerate(), 16000)
            self.assertEqual(out_wf.getsampwidth(), 2)

    def test_bhashini_online_pipeline_mocked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".bhashini.json"
            engine = BhashiniEngine(config_path=cfg_path)
            self.assertFalse(engine.is_configured())
            with self.assertRaises(RuntimeError):
                engine.translate_sentences(["Hello"], "en-kn")

            status = engine.save_credentials("user123456", "ulcaKey999999")
            self.assertTrue(status["configured"])
            self.assertTrue(status["online_only"])

            class FakeResp:
                def __init__(self, payload):
                    self.status_code = 200
                    self._payload = payload
                    self.text = ""

                def json(self):
                    return self._payload

            def fake_post(url, json=None, headers=None, timeout=20):
                if "getModelsPipeline" in url:
                    return FakeResp(
                        {
                            "pipelineResponseConfig": [{"config": [{"serviceId": "ai4bharat/indictrans-v2"}]}],
                            "pipelineInferenceAPIEndPoint": {
                                "callbackUrl": "https://dhruva-api.bhashini.gov.in/services/inference/pipeline",
                                "inferenceApiKey": {"name": "Authorization", "value": "inf-token"},
                            },
                        }
                    )
                return FakeResp(
                    {"pipelineResponse": [{"output": [{"target": "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"}]}]}
                )

            with patch("translator_engine.requests.post", side_effect=fake_post):
                out = engine.translate_sentences(["Hello, how are you?"], "en-kn")
                self.assertEqual(out, ["ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"])

            cleared = engine.clear_credentials()
            self.assertFalse(cleared["configured"])

    def test_elevenlabs_stt_tts_and_local_backup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".elevenlabs.json"
            el_eng = ElevenLabsEngine(config_path=cfg_path)
            status = el_eng.save_config("sk_test1234567890", "voice123")
            self.assertTrue(status["configured"])

            class FakeResp:
                def __init__(self, status_code, payload=None, content=b""):
                    self.status_code = status_code
                    self._payload = payload or {}
                    self.content = content
                    self.text = ""

                def json(self):
                    return self._payload

            with patch("audio_processor.requests.post", return_value=FakeResp(200, {"text": "ನಮಸ್ಕಾರ", "language_code": "kn"})):
                txt, lang = el_eng.transcribe_audio(b"RIFF0000WAVE", language="kn")
                self.assertEqual(txt, "ನಮಸ್ಕಾರ")
                self.assertEqual(lang, "kn")

            with patch("audio_processor.requests.post", return_value=FakeResp(200, content=b"ID3fakemp3")):
                audio_bytes, label = el_eng.synthesize_speech("ನಮಸ್ಕಾರ")
                self.assertEqual(audio_bytes, b"ID3fakemp3")
                self.assertIn("ElevenLabs TTS", label)

            # Verify automatic fallback to LocalWhisperEngine when online STT fails
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 8000)

            local_whisper = LocalWhisperEngine("tiny")
            with patch.object(el_eng, "transcribe_audio", side_effect=RuntimeError("offline")), \
                 patch("audio_processor._recognize_google_wav", side_effect=RuntimeError("offline")), \
                 patch.object(local_whisper, "transcribe_audio", return_value=("hello offline", "en")):
                res = transcribe_audio_bytes(
                    buf.getvalue(),
                    language="en",
                    asr_engine="auto",
                    elevenlabs_engine=el_eng,
                    local_whisper_engine=local_whisper,
                )
                self.assertEqual(res["text"], "hello offline")
                self.assertTrue(res["fallback_used"])
                self.assertIn("Local Whisper", res["asr_engine"])

    def test_online_translation_fallback_to_local_nllb(self):
        with patch.object(self.svc.online, "translate_sentences", side_effect=RuntimeError("no internet")):
            res = self.svc.translate("Hello everyone.", direction="en-kn", engine="online")
            self.assertTrue(res["fallback_used"])
            self.assertIn("Local Backup", res["engine_used"])
            self.assertRegex(res["translated_text"], r"[\u0C80-\u0CFF]")

    def test_nvidia_ocr_and_tesseract_backup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".nvidia.json"
            nv = NvidiaOcrEngine(config_path=cfg_path)
            status = nv.save_config("nvapi-test1234567890")
            self.assertTrue(status["configured"])

            en_img = _make_sample_image_bytes(
                "Welcome to Bengaluru.",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            )

            class FakeResp:
                def __init__(self, status_code, payload=None, text=""):
                    self.status_code = status_code
                    self._payload = payload or {}
                    self.text = text

                def json(self):
                    return self._payload

            # 1. Mocked 200 NVIDIA Nemotron vision response with <think> block stripped
            with patch(
                "document_processor.requests.post",
                return_value=FakeResp(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "<think>Reading text...</think>\nWelcome to Bengaluru."
                                }
                            }
                        ]
                    },
                ),
            ):
                res_ok = extract_text_from_image_bytes(en_img, ocr_engine="auto", nvidia_engine=nv)
                self.assertEqual(res_ok["text"], "Welcome to Bengaluru.")
                self.assertFalse(res_ok["fallback_used"])
                self.assertIn("NVIDIA", res_ok["ocr_engine"])

            # 2. Simulated 503 outage -> automatic fallback to local Tesseract
            with patch(
                "document_processor.requests.post",
                return_value=FakeResp(
                    503,
                    text='{"error":{"message":"content safety screening is temporarily unavailable"}}',
                ),
            ):
                res_fb = extract_text_from_image_bytes(en_img, ocr_engine="auto", nvidia_engine=nv)
                self.assertIn("Bengaluru", res_fb["text"])
                self.assertTrue(res_fb["fallback_used"])
                self.assertIn("Local Backup", res_fb["ocr_engine"])


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(40):
            try:
                r = requests.get(f"{cls.base}/api/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=3)

    def test_frontend_and_health(self):
        r = requests.get(f"{self.base}/", timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertIn("NudiBridge Studio", r.text)

        h = requests.get(f"{self.base}/api/health", timeout=5).json()
        self.assertTrue(h["ok"])
        self.assertTrue(h["ocr"]["kan_available"])
        self.assertTrue(h["bhashini"]["online_only"])
        self.assertTrue(h["elevenlabs"]["configured"])
        self.assertTrue(h["nvidia_ocr"]["configured"])
        self.assertIn("model", h["local_whisper"])

    def test_translate_and_extract_endpoints(self):
        tr = requests.post(
            f"{self.base}/api/translate",
            json={"text": "How are you today? I am fine.", "direction": "en-kn", "engine": "nllb"},
            timeout=60,
        )
        self.assertEqual(tr.status_code, 200)
        data = tr.json()
        self.assertEqual(len(data["pairs"]), 2)
        self.assertRegex(data["translated_text"], r"[\u0C80-\u0CFF]")

        img_bytes = _make_sample_image_bytes(
            "Bengaluru is a garden city.",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
        im_res = requests.post(
            f"{self.base}/api/extract-image",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"enhance": "true"},
            timeout=20,
        )
        self.assertEqual(im_res.status_code, 200)
        self.assertIn("Bengaluru", im_res.json()["text"])

        pdf_bytes = _make_digital_pdf_bytes("Testing PDF API endpoint.")
        pdf_res = requests.post(
            f"{self.base}/api/extract-pdf",
            files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
            timeout=20,
        )
        self.assertEqual(pdf_res.status_code, 200)
        self.assertIn("Testing PDF API endpoint", pdf_res.json()["text"])

    def test_voice_to_nllb_endpoint(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 8000)

        with patch("app.elevenlabs_engine.transcribe_audio", return_value=("Good morning everyone.", "en")):
            vt_res = requests.post(
                f"{self.base}/api/voice-translate",
                files={"file": ("voice.wav", buf.getvalue(), "audio/wav")},
                data={"language": "en", "direction": "en-kn", "asr_engine": "elevenlabs"},
                timeout=60,
            )
        self.assertEqual(vt_res.status_code, 200)
        payload = vt_res.json()
        self.assertEqual(payload["transcript"], "Good morning everyone.")
        self.assertEqual(payload["stt"]["asr_engine"], "ElevenLabs Scribe (Online)")
        self.assertIn("NLLB-200", payload["translation"]["engine_used"])
        self.assertRegex(payload["translation"]["translated_text"], r"[\u0C80-\u0CFF]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
