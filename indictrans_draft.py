import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image
import pytesseract
import pypdfium2 as pdfium
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# UI Theme Setup
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

ROYAL_BG = "#0B132B"
PANEL_BG = "#1C2541"
ACCENT_BLUE = "#3A86FF"
ACCENT_HOVER = "#2667FF"
TEXT_COLOR = "#F8F9FA"


class IndicTransEngine:
    """Handles lazy-loading and inference for AI4Bharat IndicTrans2 models."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}
        self.tokenizers = {}

    def _load_model(self, direction: str):
        if direction in self.models:
            return

        repo_id = (
            "ai4bharat/indictrans2-en-indic-1B"
            if direction == "en-kn"
            else "ai4bharat/indictrans2-indic-en-1B"
        )

        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            repo_id,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        model.eval()

        self.tokenizers[direction] = tokenizer
        self.models[direction] = model

    def translate_paragraph(self, text: str, direction: str) -> str:
        text = text.strip()
        if not text:
            return ""

        self._load_model(direction)
        tokenizer = self.tokenizers[direction]
        model = self.models[direction]

        src_lang = "eng_Latn" if direction == "en-kn" else "kan_Knda"
        tgt_lang = "kan_Knda" if direction == "en-kn" else "eng_Latn"

        # Split by lines to preserve paragraph structure and prevent token truncation
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        tagged_lines = [f"{src_lang} {tgt_lang} {line}" for line in lines]

        inputs = tokenizer(
            tagged_lines,
            truncation=True,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=4,
                num_return_sequences=1,
            )

        decoded = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return "\n".join(decoded)


class TranslatorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("IndicTrans2 Studio — Kannada ↔ English Sentence Translator")
        self.geometry("1120x680")
        self.minsize(920, 560)
        self.configure(fg_color=ROYAL_BG)

        self.engine = IndicTransEngine()
        self.direction = tk.StringVar(value="kn-en")  # Default: Kannada -> English

        self._build_ui()

    def _build_ui(self):
        # Top Header Bar
        header = ctk.CTkFrame(self, fg_color=PANEL_BG, corner_radius=12, height=64)
        header.pack(fill="x", padx=18, pady=(16, 10))
        header.pack_propagate(False)

        title_lbl = ctk.CTkLabel(
            header,
            text="Kannada ↔ English Neural Translator",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=TEXT_COLOR,
        )
        title_lbl.pack(side="left", padx=20)

        # Direction Selector & Swap
        controls_frame = ctk.CTkFrame(header, fg_color="transparent")
        controls_frame.pack(side="right", padx=16)

        self.dir_label = ctk.CTkLabel(
            controls_frame,
            text="Kannada  ➔  English",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#90E0EF",
        )
        self.dir_label.pack(side="left", padx=(0, 12))

        swap_btn = ctk.CTkButton(
            controls_frame,
            text="⇄ Swap Language",
            width=140,
            height=34,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._toggle_direction,
        )
        swap_btn.pack(side="left")

        # Main Split Workspace
        workspace = ctk.CTkFrame(self, fg_color="transparent")
        workspace.pack(fill="both", expand=True, padx=18, pady=6)
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_columnconfigure(1, weight=1)
        workspace.grid_rowconfigure(0, weight=1)

        # Left Card: Input
        left_card = ctk.CTkFrame(workspace, fg_color=PANEL_BG, corner_radius=14)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 9))

        left_top = ctk.CTkFrame(left_card, fg_color="transparent")
        left_top.pack(fill="x", padx=14, pady=(12, 6))

        self.src_header = ctk.CTkLabel(
            left_top,
            text="Source Text (ಕನ್ನಡ)",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.src_header.pack(side="left")

        # File Import Toolbar
        import_bar = ctk.CTkFrame(left_top, fg_color="transparent")
        import_bar.pack(side="right")

        ctk.CTkButton(
            import_bar,
            text="📄 Import PDF",
            width=105,
            height=30,
            fg_color="#2B3A67",
            hover_color=ACCENT_BLUE,
            command=self._load_pdf,
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            import_bar,
            text="🖼️ Scan Image",
            width=105,
            height=30,
            fg_color="#2B3A67",
            hover_color=ACCENT_BLUE,
            command=self._load_image,
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            import_bar,
            text="Clear",
            width=64,
            height=30,
            fg_color="#3D405B",
            hover_color="#E63946",
            command=self._clear_all,
        ).pack(side="left", padx=(4, 0))

        self.input_box = ctk.CTkTextbox(
            left_card,
            font=ctk.CTkFont(family="Noto Sans Kannada", size=15),
            fg_color="#111936",
            text_color=TEXT_COLOR,
            corner_radius=10,
            wrap="word",
        )
        self.input_box.pack(fill="both", expand=True, padx=14, pady=(4, 14))

        # Right Card: Output
        right_card = ctk.CTkFrame(workspace, fg_color=PANEL_BG, corner_radius=14)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(9, 0))

        right_top = ctk.CTkFrame(right_card, fg_color="transparent")
        right_top.pack(fill="x", padx=14, pady=(12, 6))

        self.tgt_header = ctk.CTkLabel(
            right_top,
            text="Translated Output (English)",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.tgt_header.pack(side="left")

        ctk.CTkButton(
            right_top,
            text="📋 Copy Result",
            width=110,
            height=30,
            fg_color="#2B3A67",
            hover_color=ACCENT_BLUE,
            command=self._copy_output,
        ).pack(side="right")

        self.output_box = ctk.CTkTextbox(
            right_card,
            font=ctk.CTkFont(family="Noto Sans Kannada", size=15),
            fg_color="#111936",
            text_color="#E0FBFC",
            corner_radius=10,
            wrap="word",
            state="disabled",
        )
        self.output_box.pack(fill="both", expand=True, padx=14, pady=(4, 14))

        # Bottom Action & Status Bar
        footer = ctk.CTkFrame(self, fg_color=PANEL_BG, corner_radius=12, height=62)
        footer.pack(fill="x", padx=18, pady=(8, 16))
        footer.pack_propagate(False)

        self.status_lbl = ctk.CTkLabel(
            footer,
            text="Ready • Supports Text, PDF & Image OCR (kan+eng)",
            font=ctk.CTkFont(size=13),
            text_color="#A8DADC",
        )
        self.status_lbl.pack(side="left", padx=20)

        self.translate_btn = ctk.CTkButton(
            footer,
            text="Translate Sentence(s) ➔",
            width=210,
            height=38,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._start_translation,
        )
        self.translate_btn.pack(side="right", padx=18)

    def _toggle_direction(self):
        if self.direction.get() == "kn-en":
            self.direction.set("en-kn")
            self.dir_label.configure(text="English  ➔  Kannada")
            self.src_header.configure(text="Source Text (English)")
            self.tgt_header.configure(text="Translated Output (ಕನ್ನಡ)")
        else:
            self.direction.set("kn-en")
            self.dir_label.configure(text="Kannada  ➔  English")
            self.src_header.configure(text="Source Text (ಕನ್ನಡ)")
            self.tgt_header.configure(text="Translated Output (English)")

        # Swap existing text if output is present
        current_out = self.output_box.get("1.0", "end").strip()
        if current_out:
            self.input_box.delete("1.0", "end")
            self.input_box.insert("1.0", current_out)
            self._set_output("")

    def _set_output(self, text: str):
        self.output_box.configure(state="normal")
        self.output_box.delete("1.0", "end")
        self.output_box.insert("1.0", text)
        self.output_box.configure(state="disabled")

    def _clear_all(self):
        self.input_box.delete("1.0", "end")
        self._set_output("")
        self.status_lbl.configure(text="Cleared workspace.")

    def _copy_output(self):
        text = self.output_box.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.status_lbl.configure(text="Copied translated text to clipboard.")

    def _load_pdf(self):
        path = filedialog.askopenfilename(
            title="Select PDF Document",
            filetypes=[("PDF Files", "*.pdf")],
        )
        if not path:
            return

        self.status_lbl.configure(text=f"Extracting text from {os.path.basename(path)}...")
        threading.Thread(target=self._extract_pdf_worker, args=(path,), daemon=True).start()

    def _extract_pdf_worker(self, path: str):
        try:
            pdf = pdfium.PdfDocument(path)
            extracted_pages = []

            for i in range(len(pdf)):
                page = pdf[i]
                textpage = page.get_textpage()
                page_text = textpage.get_text_range().strip()

                # Fallback to OCR if the PDF page is a scanned image with no selectable text
                if not page_text:
                    bitmap = page.render(scale=2.0)
                    pil_image = bitmap.to_pil()
                    page_text = pytesseract.image_to_string(pil_image, lang="kan+eng").strip()

                if page_text:
                    extracted_pages.append(page_text)

            full_text = "\n\n".join(extracted_pages)
            self.after(0, self._on_extraction_done, full_text, os.path.basename(path))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("PDF Error", str(exc)))

    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tiff")],
        )
        if not path:
            return

        self.status_lbl.configure(text=f"Running Kannada+English OCR on {os.path.basename(path)}...")
        threading.Thread(target=self._extract_image_worker, args=(path,), daemon=True).start()

    def _extract_image_worker(self, path: str):
        try:
            img = Image.open(path)
            text = pytesseract.image_to_string(img, lang="kan+eng").strip()
            self.after(0, self._on_extraction_done, text, os.path.basename(path))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("OCR Error", str(exc)))

    def _on_extraction_done(self, text: str, filename: str):
        if not text:
            self.status_lbl.configure(text=f"No readable text found in {filename}.")
            return
        self.input_box.delete("1.0", "end")
        self.input_box.insert("1.0", text)
        self.status_lbl.configure(text=f"Loaded text from {filename}. Click Translate to process.")

    def _start_translation(self):
        src_text = self.input_box.get("1.0", "end").strip()
        if not src_text:
            messagebox.showinfo("Empty Input", "Type text, import a PDF, or scan an image first.")
            return

        self.translate_btn.configure(state="disabled", text="Translating...")
        self.status_lbl.configure(
            text="Running IndicTrans2 neural translation (first run downloads model weights)..."
        )
        direction = self.direction.get()

        threading.Thread(
            target=self._translate_worker, args=(src_text, direction), daemon=True
        ).start()

    def _translate_worker(self, text: str, direction: str):
        try:
            result = self.engine.translate_paragraph(text, direction)
            self.after(0, self._on_translation_done, result)
        except Exception as exc:
            self.after(0, self._on_translation_error, str(exc))

    def _on_translation_done(self, result: str):
        self._set_output(result)
        self.translate_btn.configure(state="normal", text="Translate Sentence(s) ➔")
        self.status_lbl.configure(text="Translation complete.")

    def _on_translation_error(self, err: str):
        self.translate_btn.configure(state="normal", text="Translate Sentence(s) ➔")
        self.status_lbl.configure(text="Translation failed.")
        messagebox.showerror("Translation Error", err)


if __name__ == "__main__":
    app = TranslatorApp()
    app.mainloop()