# Multimodal Receipt & Document Auditor (Groq Vision)

A Streamlit web application that pairs vision and text prompts using Groq's multimodal vision model (`qwen/qwen3.8-27b`) to audit receipts, invoices, and bills, answer specific user questions, and surface uncertainty instead of guessing.

## Features
- **Image + Custom Question Input:** Upload a receipt/document (`JPG`, `JPEG`, `PNG`, `WEBP`) and ask targeted questions (line items, totals, math checks, or custom queries).
- **Structured Output & Audit Checks:** Validates responses with Pydantic and checks whether line items/subtotal + tax reconcile with the total.
- **Explicit Uncertainty Surfacing:** Uses `null` for illegible fields, lowers `confidence_level` (`High` / `Medium` / `Low`), and lists `uncertainty_warnings` for blurry/cropped images, math mismatches, or non-document inputs.

## Setup & Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/pasiketansaig5genai-blip/Multimodal-Receipt-Auditor.git](https://github.com/pasiketansaig5genai-blip/Multimodal-Receipt-Auditor.git)
   cd Multimodal-Receipt-Auditor