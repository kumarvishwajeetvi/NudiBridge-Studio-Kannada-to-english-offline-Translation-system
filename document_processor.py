"""
Document & Image Text Extraction for Kannada <-> English Translator.

Supports:
  - Pictures (PNG, JPG, JPEG, WEBP, BMP, TIFF):
      1. NVIDIA Nemotron Vision OCR (nvidia/nemotron-3-nano-omni-30b-a3b-reasoning, Online)
      2. Local Tesseract OCR (kan+eng, Offline Backup)
  - Digital & Scanned PDFs via PyMuPDF (fitz) with automatic OCR fallback
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF
import pytesseract
import requests
from PIL import Image, ImageFilter, ImageOps

APP_DIR = Path(__file__).resolve().parent
LOCAL_TESSDATA = APP_DIR / "tessdata"
NVIDIA_CONFIG_PATH = APP_DIR / ".nvidia_config.json"
NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_OCR_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class NvidiaOcrEngine:
    """Online multimodal OCR using NVIDIA NIM (Nemotron 3 Nano Omni)."""

    def __init__(self, config_path: Path = NVIDIA_CONFIG_PATH):
        self.config_path = config_path

    def _load_config(self) -> dict[str, str]:
        cfg = {
            "api_key": os.environ.get("NVIDIA_API_KEY", "").strip(),
            "model": os.environ.get("NVIDIA_OCR_MODEL", "").strip() or DEFAULT_NVIDIA_OCR_MODEL,
        }
        if self.config_path.exists():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                if saved.get("api_key"):
                    cfg["api_key"] = str(saved["api_key"]).strip()
                if saved.get("model"):
                    cfg["model"] = str(saved["model"]).strip()
            except Exception:
                pass
        return cfg

    def save_config(self, api_key: str, model: str = "") -> dict[str, Any]:
        current = self._load_config()
        payload = {
            "api_key": api_key.strip(),
            "model": (model.strip() or current["model"] or DEFAULT_NVIDIA_OCR_MODEL),
        }
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.status()

    def clear_config(self) -> dict[str, Any]:
        if self.config_path.exists():
            self.config_path.unlink()
        return self.status()

    def is_configured(self) -> bool:
        return bool(self._load_config()["api_key"])

    @staticmethod
    def _mask(secret: str) -> str:
        if not secret:
            return ""
        if len(secret) <= 10:
            return "*" * len(secret)
        return f"{secret[:7]}...{secret[-4:]}"

    def status(self) -> dict[str, Any]:
        cfg = self._load_config()
        key = cfg["api_key"]
        return {
            "online_only": True,
            "configured": bool(key),
            "key_masked": self._mask(key),
            "model": cfg["model"],
        }

    @staticmethod
    def _clean_model_output(raw: str) -> str:
        text = THINK_BLOCK_RE.sub("", raw or "").strip()
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:-1]).strip()
        return text

    def ocr_image(self, img: Image.Image) -> str:
        cfg = self._load_config()
        if not cfg["api_key"]:
            raise RuntimeError("NVIDIA API key is not configured.")

        rgb = ImageOps.exif_transpose(img).convert("RGB")
        if max(rgb.size) > 2048:
            resample = getattr(Image, "Resampling", Image).LANCZOS
            rgb.thumbnail((2048, 2048), resample)

        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        payload = {
            "model": cfg["model"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Extract all text visible in this image verbatim, preserving "
                                "Kannada and English scripts and line breaks exactly. "
                                "Output ONLY the extracted text without commentary."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 2048,
            "temperature": 0.0,
        }

        try:
            resp = requests.post(
                f"{NVIDIA_API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {cfg['api_key']}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=45,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"NVIDIA OCR connection failed: {exc}") from exc

        if resp.status_code != 200:
            raise RuntimeError(f"NVIDIA OCR error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected NVIDIA OCR response format: {exc}") from exc

        return self._clean_model_output(content)

    def test_connection(self) -> dict[str, Any]:
        cfg = self._load_config()
        if not cfg["api_key"]:
            raise RuntimeError("NVIDIA API key is not configured.")

        resp = requests.get(
            f"{NVIDIA_API_BASE}/models",
            headers={"Authorization": f"Bearer {cfg['api_key']}"},
            timeout=15,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"NVIDIA auth check failed ({resp.status_code}): {resp.text[:250]}")

        model_ids = [m.get("id") for m in resp.json().get("data", []) if m.get("id")]
        model_listed = cfg["model"] in model_ids

        # Run a quick vision probe so temporary 503 screening outages are reported accurately
        probe = Image.new("RGB", (240, 80), (255, 255, 255))
        try:
            _ = self.ocr_image(probe)
            vision_ready = True
            note = "NVIDIA Nemotron OCR endpoint is live and ready."
        except Exception as exc:
            vision_ready = False
            note = f"Key authenticated (model listed: {model_listed}), but vision inference returned: {exc}"

        return {
            "ok": True,
            "model": cfg["model"],
            "model_listed": model_listed,
            "vision_ready": vision_ready,
            "note": note,
        }


def get_tessdata_dir() -> str | None:
    """Return local tessdata directory if kan.traineddata is present there."""
    if (LOCAL_TESSDATA / "kan.traineddata").exists():
        return str(LOCAL_TESSDATA)
    return None


def get_ocr_status() -> dict[str, Any]:
    """Check Tesseract binary and available Kannada/English language packs."""
    tess_dir = get_tessdata_dir()
    config = f'--tessdata-dir "{tess_dir}"' if tess_dir else ""
    try:
        langs = pytesseract.get_languages(config=config)
    except Exception as exc:
        return {
            "tesseract_available": False,
            "kan_available": False,
            "eng_available": False,
            "tessdata_dir": tess_dir,
            "error": str(exc),
        }
    return {
        "tesseract_available": True,
        "kan_available": "kan" in langs,
        "eng_available": "eng" in langs,
        "tessdata_dir": tess_dir or "system",
        "languages": langs,
    }


def _build_tess_config(extra: str = "") -> str:
    parts = ["--oem 1"]
    tess_dir = get_tessdata_dir()
    if tess_dir:
        parts.append(f'--tessdata-dir "{tess_dir}"')
    if extra:
        parts.append(extra)
    return " ".join(parts)


def preprocess_for_ocr(img: Image.Image, enhance: bool = True) -> Image.Image:
    """Fix EXIF rotation and optionally enhance contrast/resolution for OCR."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if not enhance:
        return img

    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray, cutoff=1)

    if gray.width < 1600:
        scale = min(3.0, 1600 / max(gray.width, 1))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        gray = gray.resize(
            (int(gray.width * scale), int(gray.height * scale)),
            resample,
        )

    gray = gray.filter(ImageFilter.SHARPEN)
    return gray


def make_thumbnail_data_url(img: Image.Image, max_size: tuple[int, int] = (720, 520)) -> str:
    """Create a base64 PNG preview data URL for the UI."""
    preview = ImageOps.exif_transpose(img).convert("RGB")
    resample = getattr(Image, "Resampling", Image).LANCZOS
    preview.thumbnail(max_size, resample)
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def ocr_pil_image(img: Image.Image, enhance: bool = True) -> tuple[str, str]:
    """Run Kannada + English local Tesseract OCR on a PIL image."""
    status = get_ocr_status()
    if not status.get("tesseract_available"):
        raise RuntimeError(
            f"Tesseract OCR is not available: {status.get('error', 'unknown error')}"
        )

    if status.get("kan_available") and status.get("eng_available"):
        lang = "kan+eng"
    elif status.get("kan_available"):
        lang = "kan"
    elif status.get("eng_available"):
        lang = "eng"
    else:
        raise RuntimeError("No Tesseract language data (kan/eng) found.")

    processed = preprocess_for_ocr(img, enhance=enhance)
    text = pytesseract.image_to_string(
        processed, lang=lang, config=_build_tess_config()
    ).strip()

    if not text:
        text = pytesseract.image_to_string(
            processed, lang=lang, config=_build_tess_config("--psm 6")
        ).strip()

    return text, lang


def run_ocr_on_pil_image(
    img: Image.Image,
    enhance: bool = True,
    ocr_engine: str = "auto",
    nvidia_engine: NvidiaOcrEngine | None = None,
    allow_local_fallback: bool = True,
) -> dict[str, Any]:
    """
    Run OCR using NVIDIA Nemotron (online) or Local Tesseract (offline backup).
    """
    use_nvidia = ocr_engine == "nvidia" or (
        ocr_engine == "auto" and nvidia_engine is not None and nvidia_engine.is_configured()
    )

    if use_nvidia:
        if nvidia_engine is None or not nvidia_engine.is_configured():
            if allow_local_fallback:
                text, lang = ocr_pil_image(img, enhance=enhance)
                return {
                    "text": text,
                    "ocr_lang": lang,
                    "ocr_engine": "Tesseract OCR (Local Backup)",
                    "fallback_used": True,
                    "fallback_reason": "NVIDIA API key not configured",
                }
            raise RuntimeError("NVIDIA API key is not configured.")

        try:
            text = nvidia_engine.ocr_image(img)
            model_name = nvidia_engine.status()["model"].split("/")[-1]
            return {
                "text": text,
                "ocr_lang": "kan+eng (vision)",
                "ocr_engine": f"NVIDIA {model_name} (Online)",
                "fallback_used": False,
                "fallback_reason": None,
            }
        except Exception as exc:
            if allow_local_fallback:
                text, lang = ocr_pil_image(img, enhance=enhance)
                return {
                    "text": text,
                    "ocr_lang": lang,
                    "ocr_engine": "Tesseract OCR (Local Backup)",
                    "fallback_used": True,
                    "fallback_reason": str(exc),
                }
            raise

    text, lang = ocr_pil_image(img, enhance=enhance)
    return {
        "text": text,
        "ocr_lang": lang,
        "ocr_engine": "Tesseract OCR (Local)",
        "fallback_used": False,
        "fallback_reason": None,
    }


def extract_text_from_image_bytes(
    image_bytes: bytes,
    enhance: bool = True,
    ocr_engine: str = "auto",
    nvidia_engine: NvidiaOcrEngine | None = None,
) -> dict[str, Any]:
    """Extract text and metadata from uploaded image bytes."""
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        orig = ImageOps.exif_transpose(raw_img).convert("RGB")
        width, height = orig.size
        ocr_res = run_ocr_on_pil_image(
            orig,
            enhance=enhance,
            ocr_engine=ocr_engine,
            nvidia_engine=nvidia_engine,
        )
        preview_url = make_thumbnail_data_url(orig)

    return {
        "text": ocr_res["text"],
        "width": width,
        "height": height,
        "ocr_lang": ocr_res["ocr_lang"],
        "ocr_engine": ocr_res["ocr_engine"],
        "fallback_used": ocr_res["fallback_used"],
        "fallback_reason": ocr_res["fallback_reason"],
        "preview_data_url": preview_url,
    }


def extract_text_from_pdf_bytes(
    pdf_bytes: bytes,
    force_ocr: bool = False,
    max_pages: int = 25,
    enhance_ocr: bool = True,
    ocr_engine: str = "auto",
    nvidia_engine: NvidiaOcrEngine | None = None,
) -> dict[str, Any]:
    """
    Extract text from a PDF file.

    Uses direct digital text extraction via PyMuPDF when available, and
    automatically renders pages at 250 DPI for OCR (NVIDIA Nemotron with
    local Tesseract backup) when a page is scanned or force_ocr=True.
    """
    max_pages = max(1, min(int(max_pages), 100))
    page_details: list[dict[str, Any]] = []
    extracted_chunks: list[str] = []
    ocr_pages = 0
    digital_pages = 0
    ocr_lang_used = None
    ocr_engine_used = None
    any_fallback = False
    fallback_reason = None

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
        limit = min(total_pages, max_pages)

        for idx in range(limit):
            page = doc[idx]
            page_text = "" if force_ocr else page.get_text("text").strip()
            method = "digital"

            if len(page_text) < 20:
                method = "ocr"
                pix = page.get_pixmap(dpi=250)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                ocr_res = run_ocr_on_pil_image(
                    img,
                    enhance=enhance_ocr,
                    ocr_engine=ocr_engine,
                    nvidia_engine=nvidia_engine,
                )
                page_text = ocr_res["text"]
                ocr_lang_used = ocr_res["ocr_lang"]
                ocr_engine_used = ocr_res["ocr_engine"]
                if ocr_res["fallback_used"]:
                    any_fallback = True
                    fallback_reason = ocr_res["fallback_reason"]
                ocr_pages += 1
            else:
                digital_pages += 1

            page_details.append(
                {
                    "page": idx + 1,
                    "method": method,
                    "char_count": len(page_text),
                    "text": page_text,
                }
            )
            if page_text:
                extracted_chunks.append(page_text)

    return {
        "text": "\n\n".join(extracted_chunks),
        "total_pages": total_pages,
        "processed_pages": len(page_details),
        "truncated": total_pages > max_pages,
        "digital_pages": digital_pages,
        "ocr_pages": ocr_pages,
        "ocr_lang": ocr_lang_used,
        "ocr_engine": ocr_engine_used,
        "fallback_used": any_fallback,
        "fallback_reason": fallback_reason,
        "pages": page_details,
    }
