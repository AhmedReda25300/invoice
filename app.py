"""
Invoice Extraction Web UI (2-Step Validation)
--------------------------
Streamlit app that:
1. Takes a OneDrive shared folder link (or local folder path)
2. Downloads/reads PDFs from it
3. Step 1: Classifies pages and extracts actual ZATCA invoice data using Gemini
4. Step 2: Validates the extracted values against user rules and produces an ok/no/note status
5. Displays results in a spreadsheet-style table (Status + Line Items)
6. Exports to Excel (.xlsx)

Run:
    streamlit run app.py
"""

import base64
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

try:
    import fitz  # PyMuPDF
except ImportError:
    st.error("PyMuPDF is not installed. Run: pip install pymupdf")
    st.stop()

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    st.error("google-genai is not installed. Run: pip install google-genai")
    st.stop()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID = "gemini-2.5-flash"

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# Step 1: Extraction Prompt (Extract actual document values)
EXTRACTION_PROMPT = """Extract tax invoices from provided PDF pages and return only JSON.

Rules:
- Include only tax invoices (Tax Invoice / فاتورة ضريبية) and their continuation pages.
- Exclude non-invoice pages (PO, contract, report, ضريبة مقاول, etc.).
- Group pages belonging to the same invoice.
- Extract actual values from the document exactly as they appear.
- If a value is not found or not applicable, return null.

Return ONLY this JSON object shape:
{
    "invoices": [
        {
            "_source_pages": [1],
            "Invoice type": "simplified" | "standard",
            "Invoice number": "...",
            "Invoice issue date (gregorian calendar)": "YYYY-MM-DD",
            "Invoice type transactions": null,
            "Billing reference ID": "...",
            "Invoice QR code": "yes" | "no",
            "Supply date (gregorian calendar)": "YYYY-MM-DD",
            "Supply end date": "YYYY-MM-DD",
            "Reasons for issuance of credit / debit note": null,
            "seller": {
                "Seller name": "...",
                "VAT number (registered) or Group VAT number": "...",
                "Other seller ID": "...",
                "Address - Street": "...",
                "Address - Additional street": "...",
                "Address - Building number": "...",
                "Address - Additional number": "...",
                "Address - City": "...",
                "Address - Postal code": "...",
                "Address - Province/State": "...",
                "Address - District": "...",
                "Address - Country code": "..."
            },
            "buyer": {
                "Buyer name": "...",
                "VAT number (registered) or Group VAT number": "...",
                "Other buyer ID": "...",
                "Address - Street": "...",
                "Address - Additional street": "...",
                "Address - Building number": "...",
                "Address - Additional number": "...",
                "Address - City": "...",
                "Address - Postal code": "...",
                "Address - Province/State": "...",
                "Address - District": "...",
                "Address - Country code": "..."
            },
            "totals": {
                "Document level allowance amount": null,
                "Currency for document level allowance amount": "...",
                "Invoice total amount without VAT": 0.0,
                "Currency for invoice total amount without VAT": "...",
                "Invoice total VAT amount in accounting currency": 0.0,
                "Currency for invoice total VAT amount in accounting currency": "...",
                "Invoice total amount with VAT": 0.0,
                "Currency for invoice total amount with VAT": "...",
                "Amount due for payment": 0.0,
                "Currency for amount due for payment": "..."
            },
            "vat_breakdown": [
                {
                    "VAT category code": "...",
                    "VAT category rate": 15.0,
                    "VAT exemption reason text": null
                }
            ],
            "invoice_lines": [
                {
                    "Item name": "...",
                    "Invoiced quantity": 1.0,
                    "Invoiced item VAT rate": 15.0,
                    "Invoice line net amount": 0.0,
                    "Currency for invoice line net amount": "...",
                    "Invoice line allowance amount (discount or rebate amount)": null,
                    "Currency for line allowance amount": "...",
                    "VAT line amount": 0.0,
                    "Currency for VAT line amount": "...",
                    "Line amount inclusive VAT": 0.0,
                    "Currency for line amount inclusive VAT": "..."
                }
            ]
        }
    ]
}

If no invoices are found: {"invoices": []}
Return ONLY JSON. Do not include explanations."""


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

@st.cache_resource
def get_client():
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        st.error("No API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env")
        st.stop()
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# OneDrive helpers
# ---------------------------------------------------------------------------

def _encode_sharing_url(url: str) -> str:
    """Convert a OneDrive sharing URL to a share token for the Graph API."""
    encoded = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    return f"u!{encoded}"


def download_pdfs_from_onedrive(share_url: str) -> list[tuple[str, bytes]]:
    """Download all PDF files from a OneDrive shared folder link."""
    token = _encode_sharing_url(share_url.strip())
    api_base = f"https://api.onedrive.com/v1.0/shares/{token}/root"

    resp = requests.get(f"{api_base}/children", timeout=30)

    if resp.status_code == 200:
        items = resp.json().get("value", [])
    else:
        resp2 = requests.get(f"{api_base}", timeout=30)
        if resp2.status_code == 200:
            item = resp2.json()
            if item.get("file") and item.get("name", "").lower().endswith(".pdf"):
                dl_url = item.get("@content.downloadUrl")
                if dl_url:
                    data = requests.get(dl_url, timeout=120).content
                    return [(item["name"], data)]
            return []
        else:
            st.error(f"Could not access OneDrive link. Status: {resp.status_code}. Make sure the link is a publicly shared folder.")
            return []

    pdfs = []
    for item in items:
        name = item.get("name", "")
        if not name.lower().endswith(".pdf"):
            continue
        dl_url = item.get("@content.downloadUrl")
        if dl_url:
            data = requests.get(dl_url, timeout=120).content
            pdfs.append((name, data))

    for item in items:
        if "folder" in item:
            folder_id = item.get("id")
            folder_name = item.get("name", "")
            children_url = f"{api_base}:/{folder_name}:/children"
            child_resp = requests.get(children_url, timeout=30)
            if child_resp.status_code == 200:
                for child in child_resp.json().get("value", []):
                    cname = child.get("name", "")
                    if cname.lower().endswith(".pdf"):
                        cdl = child.get("@content.downloadUrl")
                        if cdl:
                            data = requests.get(cdl, timeout=120).content
                            pdfs.append((f"{folder_name}/{cname}", data))

    return pdfs


# ---------------------------------------------------------------------------
# LLM Validation / Processing
# ---------------------------------------------------------------------------

def clean_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        text = text[first : last + 1]
    return text.strip()


def build_validation_instruction(validation_context: dict | None) -> str:
    """Build a compact instruction for optional user-provided validation targets."""
    if not validation_context:
        return ""

    lines = []
    invoice_number = (validation_context.get("match_invoice") or "").strip()
    match_name = (validation_context.get("match_name") or "").strip()
    name_target = (validation_context.get("name_target") or "Seller").strip()
    match_vat = (validation_context.get("match_vat") or "").strip()
    vat_target = (validation_context.get("vat_target") or "Seller").strip()
    date_from = validation_context.get("date_from")
    date_to = validation_context.get("date_to")

    if invoice_number:
        lines.append(f"- Invoice number: expected '{invoice_number}'.")
    if match_name:
        target_path = "seller.'Seller name'" if name_target == "Seller" else "buyer.'Buyer name'"
        lines.append(f"- {target_path}: expected '{match_name}'.")
    if match_vat:
        target_path = "seller.'VAT number...'" if vat_target == "Seller" else "buyer.'VAT number...'"
        lines.append(f"- {target_path}: expected '{match_vat}'.")
    if date_from and date_to:
        lines.append(f"- 'Invoice issue date...': must be between {date_from} and {date_to}.")
    elif date_from:
        lines.append(f"- 'Invoice issue date...': must be on or after {date_from}.")
    elif date_to:
        lines.append(f"- 'Invoice issue date...': must be on or before {date_to}.")

    if not lines:
        return ""

    return (
        "User provided the following specific validation rules:\n"
        + "\n".join(lines) +
        "\n\nFor the fields mentioned above, if the extracted value does not match the expected rule, "
        "output 'note: <reason>'. For VAT number, only check for exact match. Do not enforce format."
    )


def validate_extracted_invoices(
    client, extracted_invoices: list[dict], validation_context: dict | None, filename: str, retries: int = 3
) -> list[dict]:
    """Step 2: Take the extracted JSON and translate all values to 'ok', 'no', or 'note: ...' via LLM."""
    if not extracted_invoices:
        return []
    if "_error" in extracted_invoices[0]:
        return extracted_invoices

    instruction = build_validation_instruction(validation_context)
    
    system_instruction = f"""You are a data validation assistant.
Your task is to take an extracted invoice JSON object and return a JSON object with the EXACT SAME STRUCTURE, but with every leaf value (strings, numbers, nulls, booleans) replaced by one of:
- "ok" : if the value is present, not null, and matches user validation rules.
- "no" : if the value is null, missing, empty, or false.
- "note: [reason]" : if the value is present but fails the validation rules (explain why).

{instruction if instruction else "No specific user rules. Just check for presence (ok) vs absence (no)."}

Keep all JSON keys, arrays, and nested structures completely identical. Return ONLY valid JSON."""

    prompt = json.dumps({"invoices": extracted_invoices}, ensure_ascii=False)
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            raw = response.text or ""
            cleaned = clean_json_text(raw)
            result = json.loads(cleaned)

            validated = result.get("invoices", [])
            for inv in validated:
                inv["_source_file"] = filename
            return validated
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 ** attempt)

    return [{"_error": f"Validation Failed: {last_error}", "_source_file": filename}]


def process_pdf_bytes(
    client,
    pdf_bytes: bytes,
    filename: str,
    retries: int = 3,
    validation_context: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Process a PDF (as bytes). Returns (extracted_invoices, validated_invoices)."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)

    parts = []
    for i in range(total_pages):
        parts.append(f"Page {i + 1}:")
        mat = fitz.Matrix(2, 2)
        pix = doc[i].get_pixmap(matrix=mat)
        parts.append(
            genai_types.Part.from_bytes(data=pix.tobytes("png"), mime_type="image/png")
        )
    parts.append(
        f"Above are {total_pages} pages. Classify each page and extract structured "
        f"invoice data for every tax invoice found, as described in your instructions."
    )

    last_error = None
    extracted_invoices = []

    # Step 1: Extract Actual Values
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=parts,
                config=genai_types.GenerateContentConfig(
                    system_instruction=EXTRACTION_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            raw = response.text or ""
            cleaned = clean_json_text(raw)
            result = json.loads(cleaned)

            extracted_invoices = result.get("invoices", [])
            for inv in extracted_invoices:
                inv["_source_file"] = filename
            break
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 ** attempt)
    else:
        extracted_invoices = [{"_error": f"Extraction Failed: {last_error}", "_source_file": filename}]

    doc.close()

    # Step 2: Validate Values
    validated_invoices = validate_extracted_invoices(client, extracted_invoices, validation_context, filename, retries)

    return extracted_invoices, validated_invoices


# ---------------------------------------------------------------------------
# Flatten DataFrames
# ---------------------------------------------------------------------------

def invoices_to_dataframe(invoices: list[dict]) -> pd.DataFrame:
    """Convert list of invoice dicts into a flat DataFrame based on the schema."""
    rows = []
    for inv in invoices:
        if "_error" in inv:
            rows.append({"Source File": inv.get("_source_file", ""), "Error": inv["_error"]})
            continue

        seller = inv.get("seller", {}) or {}
        buyer = inv.get("buyer", {}) or {}
        totals = inv.get("totals", {}) or {}

        row = {
            "Invoice Number": inv.get("Invoice number"),
            "Invoice Date": inv.get("Invoice issue date (gregorian calendar)"),
            "Invoice Type Transactions": inv.get("Invoice type transactions"),
            "Billing Reference ID": inv.get("Billing reference ID"),
            "QR Code": inv.get("Invoice QR code"),
            "Supply Date": inv.get("Supply date (gregorian calendar)"),
            "Supply End Date": inv.get("Supply end date"),
            "Credit/Debit Note Reason": inv.get("Reasons for issuance of credit / debit note"),
            # Seller
            "Seller Name": seller.get("Seller name"),
            "Seller VAT": seller.get("VAT number (registered) or Group VAT number"),
            "Seller Other ID": seller.get("Other seller ID"),
            "Seller Street": seller.get("Address - Street"),
            "Seller Additional Street": seller.get("Address - Additional street"),
            "Seller Building No": seller.get("Address - Building number") or seller.get("Additional - Building number"),
            "Seller Additional No": seller.get("Address - Additional number"),
            "Seller City": seller.get("Address - City"),
            "Seller Postal Code": seller.get("Address - Seller postal code") or seller.get("Address - Postal code"),
            "Seller Province": seller.get("Address - Province/State"),
            "Seller District": seller.get("Address - District"),
            "Seller Country": seller.get("Address - Country code"),
            # Buyer
            "Buyer Name": buyer.get("Buyer name"),
            "Buyer VAT": buyer.get("VAT number (registered) or Group VAT number"),
            "Buyer Other ID": buyer.get("Other buyer ID"),
            "Buyer Street": buyer.get("Address - Street"),
            "Buyer Additional Street": buyer.get("Address - Additional street"),
            "Buyer Building No": buyer.get("Address - Building number"),
            "Buyer Additional No": buyer.get("Address - Additional number"),
            "Buyer City": buyer.get("Address - City"),
            "Buyer Postal Code": buyer.get("Address - Buyer postal code") or buyer.get("Address - Postal code"),
            "Buyer Province": buyer.get("Address - Province/State"),
            "Buyer District": buyer.get("Address - District"),
            "Buyer Country": buyer.get("Address - Country code"),
            # Totals
            "Total Without VAT": totals.get("Invoice total amount without VAT"),
            "Total VAT": totals.get("Invoice total VAT amount in accounting currency"),
            "Total With VAT": totals.get("Invoice total amount with VAT"),
            "Amount Due": totals.get("Amount due for payment"),
            "Currency": totals.get("Currency for amount due for payment") or totals.get("Currency for invoice total amount with VAT"),
            # Metadata (last columns)
            "Pages": ", ".join(str(p) for p in inv.get("_source_pages", [])),
            "Source File": inv.get("_source_file", ""),
            "Invoice Type": inv.get("Invoice type"),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def invoices_to_status_dataframe(
    validated_invoices: list[dict],
    name_target: str = "Seller",
    vat_target: str = "Seller",
) -> pd.DataFrame:
    """Build invoice-level validation statuses from LLM Step 2 output (ok/no/note)."""
    status_df = invoices_to_dataframe(validated_invoices)
    if status_df.empty:
        return status_df

    comment_fields = {
        "Invoice Number",
        "Invoice Date",
    }
    if name_target == "Seller":
        comment_fields.add("Seller Name")
    else:
        comment_fields.add("Buyer Name")

    if vat_target == "Seller":
        comment_fields.add("Seller VAT")
    else:
        comment_fields.add("Buyer VAT")

    def _normalize(v, allow_comment: bool) -> str:
        text = "" if v is None else str(v).strip()
        low = text.lower()
        if low in ("yes", "ok", "true", "1"):
            return "ok"
        if low in ("no", "false", "0", "", "n/a", "na", "null", "none"):
            return "no"
        if allow_comment:
            if low.startswith("note:"):
                return text if len(text) > 6 else "note: mismatch"
            if low.startswith("comment:"):
                return f"note:{text[8:]}" if len(text) > 8 else "note: mismatch"
            return f"note: {text}"
        return "no"

    for col in status_df.columns:
        if col in ("Pages", "Source File", "Invoice Type"):
            continue
        if col == "Error":
            status_df[col] = status_df[col].apply(lambda v: "no" if str(v).strip() else "ok")
            continue
        status_df[col] = status_df[col].apply(lambda v, c=col: _normalize(v, c in comment_fields))

    return status_df


def invoices_lines_to_dataframe(extracted_invoices: list[dict]) -> pd.DataFrame:
    """Create a detailed line-items DataFrame with ACTUAL extracted values."""
    rows = []
    for inv in extracted_invoices:
        if "_error" in inv:
            continue
        inv_number = inv.get("Invoice number", "")
        source_file = inv.get("_source_file", "")
        for line in (inv.get("invoice_lines") or []):
            row = {
                "Invoice Number": inv_number,
                "Source File": source_file,
            }
            # Add all fields dynamically present in the line dict
            for k, v in line.items():
                row[k] = v
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def to_excel(df_invoices_status: pd.DataFrame, df_lines: pd.DataFrame, raw_extracted: list[dict]) -> bytes:
    """Write status invoices, actual line items, and raw extracted JSON to Excel."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_invoices_status.to_excel(writer, sheet_name="Invoices Status", index=False)
        if not df_lines.empty:
            df_lines.to_excel(writer, sheet_name="Line Items", index=False)
        raw_df = pd.DataFrame(
            [{"Raw Extracted Data JSON": json.dumps(item, ensure_ascii=False)} for item in raw_extracted]
        )
        raw_df.to_excel(writer, sheet_name="Raw JSON", index=False)
    return output.getvalue()


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Invoice Extractor", page_icon="🧾", layout="wide")
    st.title("🧾 ZATCA Invoice Extractor")
    st.markdown("Extract structured invoice data from PDFs via Gemini AI (2-Step Extract & Validate)")

    # Sidebar for input
    with st.sidebar:
        st.header("Input")
        input_method = st.radio("Source", ["OneDrive Link", "Upload PDFs", "Local Folder"])

        onedrive_url = ""
        uploaded_files = []
        local_path = ""

        if input_method == "OneDrive Link":
            onedrive_url = st.text_input(
                "OneDrive Shared Folder Link",
                placeholder="https://1drv.ms/f/... or https://onedrive.live.com/...",
            )
        elif input_method == "Upload PDFs":
            uploaded_files = st.file_uploader(
                "Upload PDF files", type=["pdf"], accept_multiple_files=True
            )
        else:
            local_path = st.text_input(
                "Local folder path",
                placeholder=r"C:\Users\...\invoices",
            )

        process_btn = st.button("🚀 Extract Invoices", type="primary", use_container_width=True)

        st.divider()
        st.header("Validation Inputs")

        match_invoice = st.text_input(
            "Expected invoice number",
            placeholder="e.g. 4674",
            key="match_invoice",
        )

        st.subheader("Date Range")
        col_from, col_to = st.columns(2)
        with col_from:
            date_from = st.date_input("From", value=None, key="date_from")
        with col_to:
            date_to = st.date_input("To", value=None, key="date_to")

        name_target = st.radio("Name target", ["Seller", "Buyer"], horizontal=True, key="name_target")
        match_name = st.text_input(
            "Expected name",
            placeholder="e.g. شركة الاتصالات",
            key="match_name",
        )

        vat_target = st.radio("VAT target", ["Seller", "Buyer"], horizontal=True, key="vat_target")
        match_vat = st.text_input(
            "Expected VAT number",
            placeholder="e.g. 310025267300003",
            key="match_vat",
        )

    # Main content
    if process_btn:
        st.session_state["extracted_invoices"] = []
        st.session_state["validated_invoices"] = []

        client = get_client()
        pdf_list: list[tuple[str, bytes]] = []

        if input_method == "OneDrive Link":
            if not onedrive_url:
                st.error("Please enter a OneDrive link.")
                st.stop()
            with st.spinner("Downloading PDFs from OneDrive..."):
                pdf_list = download_pdfs_from_onedrive(onedrive_url)
            if not pdf_list:
                st.warning("No PDF files found at the provided link.")
                st.stop()

        elif input_method == "Upload PDFs":
            if not uploaded_files:
                st.error("Please upload at least one PDF.")
                st.stop()
            for f in uploaded_files:
                pdf_list.append((f.name, f.read()))

        else:
            if not local_path:
                st.error("Please enter a folder path.")
                st.stop()
            folder = Path(local_path)
            if not folder.is_dir():
                st.error(f"Not a valid directory: {local_path}")
                st.stop()
            for pdf_file in sorted(folder.glob("**/*.pdf")):
                pdf_list.append((pdf_file.name, pdf_file.read_bytes()))
            if not pdf_list:
                st.warning("No PDF files found in the folder.")
                st.stop()

        st.info(f"Found **{len(pdf_list)}** PDF file(s). Processing...")

        all_extracted = []
        all_validated = []
        progress = st.progress(0, text="Processing PDFs...")

        for i, (filename, pdf_bytes) in enumerate(pdf_list):
            progress.progress((i) / len(pdf_list), text=f"Processing: {filename}")
            extracted_invs, validated_invs = process_pdf_bytes(
                client,
                pdf_bytes,
                filename,
                validation_context={
                    "match_invoice": match_invoice,
                    "match_name": match_name,
                    "name_target": name_target,
                    "match_vat": match_vat,
                    "vat_target": vat_target,
                    "date_from": date_from.isoformat() if date_from else "",
                    "date_to": date_to.isoformat() if date_to else "",
                },
            )
            all_extracted.extend(extracted_invs)
            all_validated.extend(validated_invs)

        progress.progress(1.0, text="Done!")

        # Store in session state
        st.session_state["extracted_invoices"] = all_extracted
        st.session_state["validated_invoices"] = all_validated

    # Display results
    if "extracted_invoices" in st.session_state and st.session_state["extracted_invoices"]:
        all_extracted = st.session_state["extracted_invoices"]
        all_validated = st.session_state["validated_invoices"]

        st.success(f"Extracted **{len(all_extracted)}** invoice(s)")

        # Build DataFrames
        df_lines = invoices_lines_to_dataframe(all_extracted)  # Actual data
        df_invoices = invoices_to_status_dataframe(
            all_validated,                                     # Validated Ok/No/Note
            name_target=name_target,
            vat_target=vat_target,
        )

        tab1, tab2, tab3 = st.tabs(["📋 Invoices (Status)", "📦 Line Items (Extracted Values)", "📄 Raw JSON (Extracted Values)"])

        with tab1:
            st.dataframe(df_invoices, use_container_width=True, height=500)

        with tab2:
            if not df_lines.empty:
                st.dataframe(df_lines, use_container_width=True, height=500)
            else:
                st.info("No line items extracted.")

        with tab3:
            st.json(all_extracted)

        st.divider()
        col1, col2, col3 = st.columns([1, 1, 2])

        with col1:
            excel_data = to_excel(df_invoices, df_lines, all_extracted)
            st.download_button(
                label="📥 Export to Excel",
                data=excel_data,
                file_name="invoices_extracted.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )

        with col2:
            json_str = json.dumps(all_extracted, ensure_ascii=False, indent=2)
            st.download_button(
                label="📥 Export JSON",
                data=json_str,
                file_name="invoices_extracted.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()