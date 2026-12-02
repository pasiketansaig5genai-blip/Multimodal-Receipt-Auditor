import base64
import io
import json
import os
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from PIL import Image
from pydantic import BaseModel, Field

# Load environment variables from .env
load_dotenv()


# ---------------------------------------------------------
# 1. Structured Schema (Surfaces Uncertainty & Bad Math)
# ---------------------------------------------------------
class LineItem(BaseModel):
    item_name: str = Field(description="Name of the purchased item or service")
    quantity: Optional[float] = Field(default=None, description="Quantity if clearly readable, else null")
    price: Optional[float] = Field(default=None, description="Line item price if clearly readable, else null")


class DocumentAnalysis(BaseModel):
    document_type: str = Field(
        description="Receipt, Invoice, Utility Bill, or Unknown (if not a financial/receipt document)"
    )
    merchant_name: Optional[str] = Field(default=None, description="Vendor or store name, or null if unreadable")
    date: Optional[str] = Field(default=None, description="Document date, or null if unreadable")
    currency: Optional[str] = Field(default=None, description="Currency symbol or code, or null if unclear")
    line_items: List[LineItem] = Field(default_factory=list, description="Extracted line items")
    subtotal: Optional[float] = Field(default=None, description="Subtotal before tax/tip, or null if unreadable")
    tax: Optional[float] = Field(default=None, description="Tax amount, or null if unreadable")
    total_amount: Optional[float] = Field(default=None, description="Final total charged, or null if unreadable")
    math_check_passed: bool = Field(
        default=False,
        description="True only when readable amounts reconcile cleanly; False if numbers conflict or are missing",
    )
    confidence_level: str = Field(
        description="Exactly one of: 'High', 'Medium', or 'Low'"
    )
    uncertainty_warnings: List[str] = Field(
        default_factory=list,
        description="Specific issues: blur, glare, cropped edges, handwritten edits, math mismatch, or non-receipt image",
    )
    custom_question_answer: str = Field(
        description="Direct answer to the user's question. State clearly when evidence is missing or uncertain."
    )


# ---------------------------------------------------------
# 2. Helper Functions for Groq Vision API
# ---------------------------------------------------------
def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("Missing GROQ_API_KEY. Add it to your .env file before running.")
        st.stop()
    return Groq(api_key=api_key)


def image_to_data_url(image: Image.Image) -> str:
    """Convert a PIL image to a base64 JPEG data URL for Groq vision chat completions."""
    rgb_image = image.convert("RGB")
    # Resize very large images to keep payload well under API limits and speed up inference
    rgb_image.thumbnail((1600, 1600))
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def audit_image_with_groq(
    client: Groq,
    model_id: str,
    image: Image.Image,
    user_prompt: str,
) -> DocumentAnalysis:
    schema_json = json.dumps(DocumentAnalysis.model_json_schema(), indent=2)
    data_url = image_to_data_url(image)

    system_prompt = (
        "You are a strict document and receipt auditor.\n"
        "Rules:\n"
        "1. Never guess or fabricate blurry, faded, cut-off, or illegible numbers or text—use null.\n"
        "2. If the image is not a receipt/invoice/bill, set document_type to 'Unknown', "
        "confidence_level to 'Low', and explain in uncertainty_warnings.\n"
        "3. Whenever clarity is questionable or math does not add up, lower confidence_level to "
        "'Medium' or 'Low' and record specific reasons in uncertainty_warnings.\n"
        "4. Return ONLY a valid JSON object matching this JSON Schema:\n"
        f"{schema_json}"
    )

    completion = client.chat.completions.create(
        model=model_id,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    )

    raw_content = completion.choices[0].message.content or "{}"
    parsed_dict = json.loads(raw_content)

    # Normalize confidence_level in case casing varies
    conf = str(parsed_dict.get("confidence_level", "Low")).strip().capitalize()
    if conf not in {"High", "Medium", "Low"}:
        conf = "Low"
    parsed_dict["confidence_level"] = conf

    return DocumentAnalysis.model_validate(parsed_dict)


# ---------------------------------------------------------
# 3. Streamlit UI
# ---------------------------------------------------------
st.set_page_config(
    page_title="Groq Multimodal Receipt & Document Auditor",
    page_icon="🧾",
    layout="centered",
)

st.title("🧾 Multimodal Receipt & Document Auditor (Groq)")
st.caption("Upload a receipt or document image and ask a targeted question using Groq vision models.")

with st.sidebar:
    st.header("Model & Settings")
    model_id = st.selectbox(
        "Groq Vision Model",
        options=["qwen/qwen3.8-27b"],
        index=0,
        help="Check Groq Console docs for current vision-capable models.",
    )
    st.markdown("---")
    st.markdown(
        "**Uncertainty Guardrails:**\n"
        "- Uses `null` instead of guessing illegible fields.\n"
        "- Flags `math_check_passed = false` on mismatches.\n"
        "- Displays prominent warnings when confidence is `Medium` or `Low`."
    )

uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
)

user_prompt = st.text_input(
    "Ask a specific question about this image:",
    value="Extract line items, check if subtotal + tax matches the total, and list any unclear or missing details.",
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Input Image", use_container_width=True)

    if st.button("Run Vision Audit", type="primary"):
        if not user_prompt.strip():
            st.warning("Please enter a question or instruction.")
        else:
            with st.spinner("Running Groq vision analysis..."):
                try:
                    client = get_groq_client()
                    result = audit_image_with_groq(client, model_id, image, user_prompt)

                    st.subheader("Audit Result")

                    # Surface uncertainty clearly instead of hiding behind false confidence
                    if result.confidence_level == "Low" or result.uncertainty_warnings:
                        st.error(f"⚠️ **Uncertainty / Warning Flags (Confidence: {result.confidence_level})**")
                        for warning in result.uncertainty_warnings:
                            st.write(f"- {warning}")
                    elif result.confidence_level == "Medium":
                        st.warning(f"⚠️ **Moderate Confidence ({result.confidence_level})** — Verify extracted figures.")
                    else:
                        st.success(f"✅ **High Confidence** — Detected `{result.document_type}`")

                    st.markdown("### 💬 Answer to Your Prompt")
                    st.info(result.custom_question_answer)

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Merchant", result.merchant_name or "Unreadable / N/A")
                    col2.metric("Date", result.date or "Unreadable / N/A")
                    total_str = (
                        f"{result.currency or ''} {result.total_amount:.2f}".strip()
                        if result.total_amount is not None
                        else "Unreadable / N/A"
                    )
                    col3.metric("Total", total_str)

                    if result.math_check_passed:
                        st.caption("🧮 **Math Check:** Passed")
                    else:
                        st.caption("🚨 **Math Check:** Failed or incomplete figures")

                    if result.line_items:
                        st.markdown("### 📋 Line Items")
                        st.table([item.model_dump() for item in result.line_items])

                    with st.expander("Inspect Validated JSON Output"):
                        st.json(result.model_dump())

                except json.JSONDecodeError as e:
                    st.error(f"Model returned invalid JSON: {e}")
                except Exception as e:
                    st.error(f"Groq API error: {e}")