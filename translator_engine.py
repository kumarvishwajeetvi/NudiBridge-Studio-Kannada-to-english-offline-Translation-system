"""
Kannada <-> English Full-Sentence Translation & Dictionary Engine.

Combines:
  1. Local Open-Source Neural Repo: Meta NLLB-200-Distilled-600M (INT8 via CTranslate2)
     for offline, full-sentence neural machine translation (kan_Knda <-> eng_Latn).
  2. Fast Online Repo: deep-translator (GoogleTranslator) for instant online translation.
  3. Local Alar Dictionary Repo (alar-dict/data -> alar.yml / .alar_cache.pkl) for
     optional word-by-word meanings & pronunciation lookup.
"""

from __future__ import annotations

import base64
import bisect
import json
import os
import pickle
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

APP_DIR = Path(__file__).resolve().parent
ALAR_YAML = APP_DIR / "alar.yml"
ALAR_CACHE = APP_DIR / ".alar_cache.pkl"
BHASHINI_CONFIG_PATH = APP_DIR / ".bhashini_config.json"
BHASHINI_ULCA_URL = "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
BHASHINI_DEFAULT_PIPELINE_ID = "64392f96daac500b55c543cd"

NLLB_CT2_REPO = os.environ.get(
    "NLLB_CT2_REPO", "JustFrederik/nllb-200-distilled-600M-ct2-int8"
)
NLLB_TOKENIZER_REPO = os.environ.get(
    "NLLB_TOKENIZER_REPO", "facebook/nllb-200-distilled-600M"
)

KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
PAREN_RE = re.compile(r"\([^)]*\)")
LEAD_RE = re.compile(r"^(?:to|a|an|the)\s+")
PLAIN_RE = re.compile(r"[a-z][a-z' -]*")

ABBREVIATIONS = (
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.",
    "e.g.", "i.e.", "etc.", "vs.", "Fig.", "No.", "Vol.",
)


def detect_direction(text: str) -> str:
    """Detect whether text is primarily Kannada ('kn-en') or English ('en-kn')."""
    kn_count = len(KANNADA_RE.findall(text))
    en_count = len(LATIN_RE.findall(text))
    if kn_count == 0 and en_count == 0:
        return "en-kn"
    if kn_count >= en_count or (kn_count > 0 and kn_count / max(kn_count + en_count, 1) >= 0.25):
        return "kn-en"
    return "en-kn"


def split_into_sentences(paragraph: str) -> list[str]:
    """
    Split a paragraph into complete sentences cleanly for both English and Kannada,
    avoiding splits on common abbreviations or decimal numbers.
    """
    text = " ".join(paragraph.strip().split())
    if not text:
        return []

    protected = text
    placeholders: dict[str, str] = {}
    for idx, abbr in enumerate(ABBREVIATIONS):
        token = f"__ABBR{idx}__"
        if abbr in protected:
            protected = protected.replace(abbr, token)
            placeholders[token] = abbr

    # Protect decimal numbers like 3.14
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)

    # Split on sentence-ending punctuation followed by whitespace
    raw_parts = re.split(r"(?<=[.!?।॥])\s+", protected)

    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("__DOT__", ".")
        for token, abbr in placeholders.items():
            restored = restored.replace(token, abbr)
        restored = restored.strip()
        if not restored:
            continue

        # Safety chunking for extremely long run-on sentences (>380 chars)
        if len(restored) <= 380:
            sentences.append(restored)
        else:
            clauses = re.split(r"(?<=[,;:])\s+", restored)
            buf = ""
            for clause in clauses:
                if len(buf) + len(clause) + 1 <= 350:
                    buf = f"{buf} {clause}".strip()
                else:
                    if buf:
                        sentences.append(buf)
                    buf = clause
            if buf:
                sentences.append(buf)

    return sentences


def split_document(text: str) -> list[list[str]]:
    """Split multi-paragraph text into paragraphs -> list of sentences."""
    paragraphs: list[list[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sents = split_into_sentences(line)
        if sents:
            paragraphs.append(sents)
    return paragraphs


class NLLBCTranslateEngine:
    """
    Offline neural sentence translator using Meta NLLB-200-Distilled-600M (INT8 CTranslate2).
    Handles both Kannada -> English (kan_Knda -> eng_Latn) and English -> Kannada (eng_Latn -> kan_Knda).
    """

    def __init__(self, repo_id: str = NLLB_CT2_REPO, tokenizer_repo: str = NLLB_TOKENIZER_REPO):
        self.repo_id = repo_id
        self.tokenizer_repo = tokenizer_repo
        self._lock = threading.Lock()
        self._translator = None
        self._tokenizer = None
        self._model_dir: str | None = None
        self._loading = False
        self._last_error: str | None = None

    def is_loaded(self) -> bool:
        return self._translator is not None and self._tokenizer is not None

    def is_cached_locally(self) -> bool:
        """Check without network if the CTranslate2 model files already exist in HF cache."""
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(self.repo_id, local_files_only=True)
            return Path(path, "model.bin").exists()
        except Exception:
            return False

    def status(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "loaded": self.is_loaded(),
            "loading": self._loading,
            "cached": self.is_loaded() or self.is_cached_locally(),
            "error": self._last_error,
        }

    def ensure_loaded(self) -> None:
        if self.is_loaded():
            return
        with self._lock:
            if self.is_loaded():
                return
            self._loading = True
            self._last_error = None
            try:
                import ctranslate2
                from huggingface_hub import snapshot_download
                from transformers import AutoTokenizer

                try:
                    model_dir = snapshot_download(self.repo_id, local_files_only=True)
                    if not Path(model_dir, "model.bin").exists():
                        model_dir = snapshot_download(self.repo_id)
                except Exception:
                    model_dir = snapshot_download(self.repo_id)
                self._model_dir = model_dir

                # Try tokenizer inside the CT2 repo first, otherwise use base NLLB repo
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                except Exception:
                    try:
                        tokenizer = AutoTokenizer.from_pretrained(
                            self.tokenizer_repo, local_files_only=True
                        )
                    except Exception:
                        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_repo)

                cpu_threads = min(os.cpu_count() or 4, 4)
                translator = ctranslate2.Translator(
                    model_dir,
                    device="cpu",
                    compute_type="int8",
                    intra_threads=cpu_threads,
                    inter_threads=1,
                )
                self._tokenizer = tokenizer
                self._translator = translator
            except Exception as exc:
                self._last_error = str(exc)
                raise
            finally:
                self._loading = False

    def translate_sentences(self, sentences: list[str], direction: str) -> list[str]:
        if not sentences:
            return []
        self.ensure_loaded()
        assert self._tokenizer is not None and self._translator is not None

        src_lang = "kan_Knda" if direction == "kn-en" else "eng_Latn"
        tgt_lang = "eng_Latn" if direction == "kn-en" else "kan_Knda"

        with self._lock:
            self._tokenizer.src_lang = src_lang
            tokenized_batch = [
                self._tokenizer.convert_ids_to_tokens(self._tokenizer.encode(sent))
                for sent in sentences
            ]

            results = self._translator.translate_batch(
                tokenized_batch,
                target_prefix=[[tgt_lang]] * len(tokenized_batch),
                beam_size=4,
                max_decoding_length=256,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
            )

            outputs: list[str] = []
            for res in results:
                hyp = res.hypotheses[0]
                if hyp and hyp[0] == tgt_lang:
                    hyp = hyp[1:]
                token_ids = self._tokenizer.convert_tokens_to_ids(hyp)
                decoded = self._tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                outputs.append(decoded)
            return outputs


class OnlineGoogleEngine:
    """Fast online full-sentence translation via Google Translate GTX API with fallback."""

    GTX_URL = "https://translate.googleapis.com/translate_a/single"

    def _translate_gtx(self, text: str, src: str, tgt: str) -> str:
        resp = requests.post(
            self.GTX_URL,
            params={"client": "gtx", "sl": src, "tl": tgt, "dt": "t"},
            data={"q": text},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        segments = payload[0] if isinstance(payload, list) and payload else []
        return "".join(seg[0] for seg in segments if isinstance(seg, list) and seg and seg[0]).strip()

    def translate_sentences(self, sentences: list[str], direction: str) -> list[str]:
        if not sentences:
            return []

        src = "kn" if direction == "kn-en" else "en"
        tgt = "en" if direction == "kn-en" else "kn"

        outputs: list[str] = []
        batch: list[str] = []
        batch_len = 0

        def flush(items: list[str]) -> list[str]:
            if not items:
                return []
            joined = "\n".join(items)
            try:
                translated = self._translate_gtx(joined, src, tgt)
                if len(items) == 1:
                    return [translated]
                lines = [ln.strip() for ln in translated.splitlines() if ln.strip()]
                if len(lines) == len(items):
                    return lines
                return [self._translate_gtx(s, src, tgt) for s in items]
            except Exception:
                # Fallback to deep_translator GoogleTranslator -> MyMemoryTranslator
                from deep_translator import GoogleTranslator, MyMemoryTranslator

                try:
                    gt = GoogleTranslator(source=src, target=tgt)
                    return [gt.translate(s) or "" for s in items]
                except Exception:
                    mm_src = "kn-IN" if src == "kn" else "en-GB"
                    mm_tgt = "en-GB" if tgt == "en" else "kn-IN"
                    mm = MyMemoryTranslator(source=mm_src, target=mm_tgt)
                    return [mm.translate(s) or "" for s in items]

        for s in sentences:
            if batch and batch_len + len(s) + 1 > 3500:
                outputs.extend(flush(batch))
                batch = [s]
                batch_len = len(s)
            else:
                batch.append(s)
                batch_len += len(s) + 1
        if batch:
            outputs.extend(flush(batch))
        return outputs


class BhashiniEngine:
    """
    Online-only Bhashini (ULCA + Dhruva) AI pipeline for Kannada <-> English
    Translation (NMT), Speech-to-Text (ASR), and Text-to-Speech (TTS).
    """

    def __init__(self, config_path: Path = BHASHINI_CONFIG_PATH):
        self.config_path = config_path
        self._lock = threading.Lock()
        self._pipeline_cache: dict[tuple[str, str, str], dict[str, str]] = {}

    def _load_credentials(self) -> dict[str, str]:
        cfg: dict[str, str] = {
            "user_id": os.environ.get("BHASHINI_USER_ID") or os.environ.get("ulcaUserID") or "",
            "ulca_api_key": os.environ.get("BHASHINI_ULCA_API_KEY") or os.environ.get("ulcaApiKey") or "",
            "inference_api_key": os.environ.get("BHASHINI_INFERENCE_API_KEY") or "",
            "pipeline_id": os.environ.get("BHASHINI_PIPELINE_ID") or BHASHINI_DEFAULT_PIPELINE_ID,
        }
        if self.config_path.exists():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                for key in ("user_id", "ulca_api_key", "inference_api_key", "pipeline_id"):
                    val = str(saved.get(key) or "").strip()
                    if val:
                        cfg[key] = val
            except Exception:
                pass
        return cfg

    def save_credentials(
        self,
        user_id: str,
        ulca_api_key: str,
        inference_api_key: str = "",
        pipeline_id: str = BHASHINI_DEFAULT_PIPELINE_ID,
    ) -> dict[str, Any]:
        payload = {
            "user_id": user_id.strip(),
            "ulca_api_key": ulca_api_key.strip(),
            "inference_api_key": inference_api_key.strip(),
            "pipeline_id": (pipeline_id or BHASHINI_DEFAULT_PIPELINE_ID).strip(),
        }
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with self._lock:
            self._pipeline_cache.clear()
        return self.status()

    def clear_credentials(self) -> dict[str, Any]:
        if self.config_path.exists():
            self.config_path.unlink()
        with self._lock:
            self._pipeline_cache.clear()
        return self.status()

    def is_configured(self) -> bool:
        creds = self._load_credentials()
        return bool(creds["user_id"] and creds["ulca_api_key"])

    @staticmethod
    def _mask(secret: str) -> str:
        if not secret:
            return ""
        if len(secret) <= 6:
            return "*" * len(secret)
        return f"{secret[:3]}...{secret[-3:]}"

    def status(self) -> dict[str, Any]:
        creds = self._load_credentials()
        return {
            "online_only": True,
            "configured": bool(creds["user_id"] and creds["ulca_api_key"]),
            "user_id_masked": self._mask(creds["user_id"]),
            "has_ulca_key": bool(creds["ulca_api_key"]),
            "has_inference_key": bool(creds["inference_api_key"]),
            "pipeline_id": creds["pipeline_id"],
        }

    def _resolve_task_config(self, task_type: str, src_lang: str, tgt_lang: str = "") -> dict[str, str]:
        cache_key = (task_type, src_lang, tgt_lang)
        with self._lock:
            if cache_key in self._pipeline_cache:
                return self._pipeline_cache[cache_key]

        creds = self._load_credentials()
        if not creds["user_id"] or not creds["ulca_api_key"]:
            raise RuntimeError(
                "Bhashini credentials are not configured. Click 'Bhashini Setup' in the header "
                "to enter your ULCA userID and ulcaApiKey (from bhashini.gov.in)."
            )

        lang_cfg: dict[str, str] = {"sourceLanguage": src_lang}
        if tgt_lang:
            lang_cfg["targetLanguage"] = tgt_lang

        body = {
            "pipelineTasks": [{"taskType": task_type, "config": {"language": lang_cfg}}],
            "pipelineRequestConfig": {"pipelineId": creds["pipeline_id"]},
        }
        headers = {
            "Content-Type": "application/json",
            "userID": creds["user_id"],
            "ulcaApiKey": creds["ulca_api_key"],
        }

        try:
            resp = requests.post(BHASHINI_ULCA_URL, json=body, headers=headers, timeout=20)
        except requests.RequestException as exc:
            raise RuntimeError(f"Bhashini is online-only and could not connect to ULCA: {exc}") from exc

        if resp.status_code != 200:
            raise RuntimeError(f"Bhashini pipeline config error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        try:
            service_id = data["pipelineResponseConfig"][0]["config"][0]["serviceId"]
            endpoint = data["pipelineInferenceAPIEndPoint"]
            callback_url = endpoint["callbackUrl"]
            api_meta = endpoint["inferenceApiKey"]
            auth_name = api_meta.get("name") or "Authorization"
            auth_value = creds["inference_api_key"] or api_meta["value"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Bhashini ULCA response structure: {exc}") from exc

        resolved = {
            "service_id": service_id,
            "callback_url": callback_url,
            "auth_name": auth_name,
            "auth_value": auth_value,
        }
        with self._lock:
            self._pipeline_cache[cache_key] = resolved
        return resolved

    def _run_compute(self, cfg: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            cfg["auth_name"]: cfg["auth_value"],
        }
        try:
            resp = requests.post(cfg["callback_url"], json=payload, headers=headers, timeout=30)
        except requests.RequestException as exc:
            raise RuntimeError(f"Bhashini is online-only and inference failed to connect: {exc}") from exc

        if resp.status_code != 200:
            # Clear cached pipeline config once on auth/service errors so next run refreshes
            with self._lock:
                self._pipeline_cache.clear()
            raise RuntimeError(f"Bhashini inference error ({resp.status_code}): {resp.text[:300]}")
        return resp.json()

    def test_connection(self) -> dict[str, Any]:
        cfg = self._resolve_task_config("translation", "en", "kn")
        return {
            "ok": True,
            "service_id": cfg["service_id"],
            "callback_url": cfg["callback_url"],
        }

    def translate_sentences(self, sentences: list[str], direction: str) -> list[str]:
        if not sentences:
            return []
        src = "kn" if direction == "kn-en" else "en"
        tgt = "en" if direction == "kn-en" else "kn"
        cfg = self._resolve_task_config("translation", src, tgt)

        outputs: list[str] = []
        # Send in batches of 15 sentences so payloads stay lightweight
        for idx in range(0, len(sentences), 15):
            chunk = sentences[idx : idx + 15]
            payload = {
                "pipelineTasks": [
                    {
                        "taskType": "translation",
                        "config": {
                            "language": {"sourceLanguage": src, "targetLanguage": tgt},
                            "serviceId": cfg["service_id"],
                        },
                    }
                ],
                "inputData": {"input": [{"source": s} for s in chunk]},
            }
            data = self._run_compute(cfg, payload)
            items = data.get("pipelineResponse", [{}])[0].get("output", [])
            for i in range(len(chunk)):
                target_txt = items[i].get("target", "") if i < len(items) else ""
                outputs.append(str(target_txt).strip())
        return outputs

    def transcribe_audio(self, wav_16k_bytes: bytes, lang: str = "kn") -> str:
        src = "kn" if lang == "kn" else "en"
        cfg = self._resolve_task_config("asr", src)
        audio_b64 = base64.b64encode(wav_16k_bytes).decode("ascii")
        payload = {
            "pipelineTasks": [
                {
                    "taskType": "asr",
                    "config": {
                        "language": {"sourceLanguage": src},
                        "serviceId": cfg["service_id"],
                        "audioFormat": "wav",
                        "samplingRate": 16000,
                    },
                }
            ],
            "inputData": {"audio": [{"audioContent": audio_b64}]},
        }
        data = self._run_compute(cfg, payload)
        outputs = data.get("pipelineResponse", [{}])[0].get("output", [])
        if not outputs:
            return ""
        return str(outputs[0].get("source") or "").strip()

    def synthesize_speech(self, text: str, lang: str = "kn", gender: str = "female") -> bytes:
        src = "kn" if lang == "kn" else "en"
        cfg = self._resolve_task_config("tts", src)
        payload = {
            "pipelineTasks": [
                {
                    "taskType": "tts",
                    "config": {
                        "language": {"sourceLanguage": src},
                        "serviceId": cfg["service_id"],
                        "gender": gender,
                        "samplingRate": 16000,
                    },
                }
            ],
            "inputData": {"input": [{"source": text}]},
        }
        data = self._run_compute(cfg, payload)
        audio_list = data.get("pipelineResponse", [{}])[0].get("audio", [])
        if not audio_list or not audio_list[0].get("audioContent"):
            raise RuntimeError("Bhashini TTS returned empty audio content.")
        return base64.b64decode(audio_list[0]["audioContent"])


class AlarDictionary:
    """
    Optional word lookup powered by V. Krishna's open Alar dictionary (alar-dict/data)
    already present in the workspace.
    """

    def __init__(self, yaml_path: Path = ALAR_YAML, cache_path: Path = ALAR_CACHE):
        self.yaml_path = yaml_path
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self.kn_en: dict[str, list[dict[str, Any]]] | None = None
        self.en_kn: dict[str, list[str]] | None = None
        self.kn_keys: list[str] = []

    def is_available(self) -> bool:
        return self.cache_path.exists() or self.yaml_path.exists()

    def ensure_loaded(self) -> bool:
        if self.kn_en is not None:
            return True
        with self._lock:
            if self.kn_en is not None:
                return True
            if self.cache_path.exists():
                try:
                    with open(self.cache_path, "rb") as f:
                        data = pickle.load(f)
                    if data.get("version") == 1:
                        self.kn_en = data["kn_en"]
                        self.en_kn = data["en_kn"]
                        self.kn_keys = sorted(self.kn_en)
                        return True
                except Exception:
                    pass
            if not self.yaml_path.exists():
                return False

            import yaml

            loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            with open(self.yaml_path, encoding="utf-8") as f:
                entries = yaml.load(f, Loader=loader) or []
            kn_en, en_kn = self._build(entries)
            self.kn_en = kn_en
            self.en_kn = en_kn
            self.kn_keys = sorted(kn_en)
            return True

    @staticmethod
    def _build(entries: list[dict[str, Any]]):
        kn_en: dict[str, list[dict[str, Any]]] = {}
        scores: dict[str, dict[str, int]] = defaultdict(dict)
        for e in entries:
            if not isinstance(e, dict):
                continue
            word = str(e.get("entry") or "").strip()
            if not word:
                continue
            defs = [
                str(d["entry"]).strip()
                for d in (e.get("defs") or [])
                if isinstance(d, dict) and d.get("entry")
            ]
            kn_en.setdefault(word, []).append(
                {"phone": str(e.get("phone") or ""), "defs": defs}
            )
            for text in defs:
                match = KANNADA_RE.search(text)
                if match:
                    text = text[: match.start()]
                text = PAREN_RE.sub(" ", text)
                for piece in re.split(r"[;,]", text):
                    piece = LEAD_RE.sub("", piece.strip(" .:-\"'").lower())
                    if not piece or not PLAIN_RE.fullmatch(piece):
                        continue
                    words = piece.split()
                    if len(words) > 4:
                        continue
                    sc = 3 if len(words) == 1 else 2
                    if scores[piece].get(word, 0) < sc:
                        scores[piece][word] = sc
        en_kn = {
            k: [w for w, _ in sorted(cands.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:25]]
            for k, cands in scores.items()
        }
        return kn_en, en_kn

    def lookup(self, word: str, limit: int = 8) -> dict[str, Any]:
        q = word.strip(" .,!?;:\"'()[]{}।॥")
        if not q:
            return {"query": word, "found": False, "entries": []}
        if not self.ensure_loaded() or self.kn_en is None or self.en_kn is None:
            return {"query": q, "found": False, "entries": [], "note": "Alar dictionary file not present."}

        if KANNADA_RE.search(q):
            entries = self.kn_en.get(q)
            note = None
            if not entries:
                for cut in range(1, 8):
                    stem = q[:-cut]
                    if len(stem) < 2:
                        break
                    if stem in self.kn_en:
                        entries = self.kn_en[stem]
                        note = f"Root match: {stem}"
                        break
            if not entries:
                idx = bisect.bisect_left(self.kn_keys, q)
                prefix_entries = []
                while idx < len(self.kn_keys) and self.kn_keys[idx].startswith(q) and len(prefix_entries) < limit:
                    k = self.kn_keys[idx]
                    for item in self.kn_en[k]:
                        prefix_entries.append({"word": k, "phone": item["phone"], "defs": item["defs"][:4]})
                    idx += 1
                if prefix_entries:
                    return {"query": q, "direction": "kn-en", "found": True, "note": f"Prefix matches for {q}", "entries": prefix_entries[:limit]}
                return {"query": q, "direction": "kn-en", "found": False, "entries": []}
            return {
                "query": q,
                "direction": "kn-en",
                "found": True,
                "note": note,
                "entries": [{"word": q, "phone": e["phone"], "defs": e["defs"][:5]} for e in entries[:limit]],
            }

        ql = LEAD_RE.sub("", q.lower())
        candidates = [ql]
        if ql.endswith("ies") and len(ql) > 4:
            candidates.append(ql[:-3] + "y")
        for suf in ("es", "s", "ing", "ed", "ly"):
            if ql.endswith(suf) and len(ql) > len(suf) + 2:
                candidates.append(ql[: -len(suf)])

        for cand in candidates:
            words = self.en_kn.get(cand)
            if words:
                out = []
                for kw in words[:limit]:
                    item = self.kn_en[kw][0]
                    out.append({"word": kw, "phone": item["phone"], "defs": item["defs"][:3]})
                return {
                    "query": q,
                    "direction": "en-kn",
                    "found": True,
                    "note": None if cand == ql else f"Stem match: {cand}",
                    "entries": out,
                }
        return {"query": q, "direction": "en-kn", "found": False, "entries": []}


class TranslationService:
    """High-level orchestrator combining sentence splitting, NLLB-200, online fallback, and Alar lookup."""

    def __init__(self):
        self.nllb = NLLBCTranslateEngine()
        self.online = OnlineGoogleEngine()
        self.bhashini = BhashiniEngine()
        self.dictionary = AlarDictionary()

    def translate(
        self,
        text: str,
        direction: str = "auto",
        engine: str = "nllb",
    ) -> dict[str, Any]:
        started = time.perf_counter()
        raw = text.strip()
        if not raw:
            return {
                "detected_direction": "en-kn",
                "src_lang": "English",
                "tgt_lang": "Kannada",
                "engine_used": engine,
                "translated_text": "",
                "pairs": [],
                "stats": {"sentences": 0, "words": 0, "chars": 0},
                "elapsed_ms": 0,
            }

        resolved_dir = detect_direction(raw) if direction == "auto" else direction
        if resolved_dir not in ("kn-en", "en-kn"):
            resolved_dir = "kn-en"

        paragraphs = split_document(raw)
        flat_sentences = [s for para in paragraphs for s in para]

        fallback_reason: str | None = None
        if engine == "bhashini":
            if not self.bhashini.is_configured():
                # Raise setup instructions immediately when Bhashini isn't configured yet
                flat_translated = self.bhashini.translate_sentences(flat_sentences, resolved_dir)
                engine_label = "Bhashini ULCA/Dhruva (Online)"
            else:
                try:
                    flat_translated = self.bhashini.translate_sentences(flat_sentences, resolved_dir)
                    engine_label = "Bhashini ULCA/Dhruva (Online)"
                except Exception as exc:
                    fallback_reason = f"Bhashini unreachable: {exc}"
                    flat_translated = self.nllb.translate_sentences(flat_sentences, resolved_dir)
                    engine_label = "NLLB-200 INT8 (Local Backup)"
        elif engine == "online":
            try:
                flat_translated = self.online.translate_sentences(flat_sentences, resolved_dir)
                engine_label = "Google Translate (Online)"
            except Exception as exc:
                fallback_reason = f"Online translator unreachable: {exc}"
                flat_translated = self.nllb.translate_sentences(flat_sentences, resolved_dir)
                engine_label = "NLLB-200 INT8 (Local Backup)"
        else:
            flat_translated = self.nllb.translate_sentences(flat_sentences, resolved_dir)
            engine_label = f"NLLB-200 INT8 ({self.nllb.repo_id})"

        # Reconstruct paragraph structure and aligned sentence pairs
        pairs: list[dict[str, Any]] = []
        para_outputs: list[str] = []
        cursor = 0
        for p_idx, para in enumerate(paragraphs):
            p_trans: list[str] = []
            for sent in para:
                tgt = flat_translated[cursor] if cursor < len(flat_translated) else ""
                cursor += 1
                p_trans.append(tgt)
                pairs.append({"paragraph": p_idx + 1, "src": sent, "tgt": tgt})
            para_outputs.append(" ".join(p_trans))

        translated_text = "\n\n".join(para_outputs)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return {
            "detected_direction": resolved_dir,
            "src_lang": "Kannada" if resolved_dir == "kn-en" else "English",
            "tgt_lang": "English" if resolved_dir == "kn-en" else "Kannada",
            "engine_used": engine_label,
            "fallback_used": bool(fallback_reason),
            "fallback_reason": fallback_reason,
            "translated_text": translated_text,
            "pairs": pairs,
            "stats": {
                "paragraphs": len(paragraphs),
                "sentences": len(flat_sentences),
                "words": len(raw.split()),
                "chars": len(raw),
            },
            "elapsed_ms": elapsed_ms,
        }
