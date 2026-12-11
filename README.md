# NudiBridge-Studio-Kannada-to-english-offline-Translation-system
NudiBridge Studio is a resilient, full-sentence Kannada ↔ English translation studio engineered for seamless online accuracy and dependable offline privacy. Instead of translating isolated words, it handles complete paragraphs, scanned documents, photos, and live speech in one unified FastAPI web interface
Core Specifications & Stack
Full-Sentence Neural Translation (translator_engine.py):
On-Device Model: Meta NLLB-200-Distilled-600M quantized to INT8 (CTranslate2) (JustFrederik/nllb-200-distilled-600M-ct2-int8 + transformers tokenizer) for offline kan_Knda ↔ eng_Latn translation.
Online Options: Bhashini ULCA / Dhruva API and Google Translate (translate_a/single + deep-translator fallback), both automatically backed up by local NLLB-200 if offline.
Dictionary Inspector: Local Alar (alar-dict/data) index for instant word-level definitions and pronunciation.
Voice Input & Speech Output (audio_processor.py):
Speech-to-Text (STT): ElevenLabs Scribe (scribe_v2 / scribe_v1), Bhashini ASR, and Google Speech Recognition, backed up locally by Faster-Whisper (tiny INT8). Transcribed speech populates the editable text box and translates on-device via NLLB-200.
Text-to-Speech (TTS): ElevenLabs (eleven_v3), Bhashini TTS, gTTS, and browser speechSynthesis fallback.
Audio Processing: In-browser 16 kHz mono PCM WAV recorder and PyAV (av) decoder (supports WAV, MP3, OGG, WEBM, M4A, FLAC).
Vision OCR & PDF Extraction (document_processor.py):
Vision LLM: NVIDIA Nemotron (nvidia/nemotron-3-nano-omni-30b-a3b-reasoning) via integrate.api.nvidia.com.
Local OCR & PDF: Tesseract OCR (kan+eng) automatic backup + PyMuPDF (pymupdf) for digital and scanned PDFs.
