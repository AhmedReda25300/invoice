"""
extract_invoice_data.py
-----------------------
Single-request pipeline: sends all PDF pages to Gemini once. The model
classifies which pages are tax invoices and extracts structured ZATCA
e-invoice JSON for each invoice it finds.

Usage:
    python extract_invoice_data.py input.pdf
    python extract_invoice_data.py input.pdf --out results.json
    python extract_invoice_data.py input_folder/

Set your Gemini API key first:
    set GEMINI_API_KEY=your_key_here        (Windows)
    export GEMINI_API_KEY=your_key_here     (Linux/macOS)
  or place it in a .env file:
    GEMINI_API_KEY=your_key_here

Requires:
    pip install pymupdf google-genai python-dotenv
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("PyMuPDF is not installed. Run:  pip install pymupdf")

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    sys.exit("google-genai is not installed. Run:  pip install google-genai")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID = "gemini-2.5-flash"

# ---------------------------------------------------------------------------
# Single unified prompt – classify + extract in one shot
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert document-classification and OCR data-extraction system
specialized in ZATCA Saudi Arabia e-invoices.

You will receive page images from a PDF document (one image per page, labelled
"Page 1", "Page 2", etc.).

Your job has TWO parts — do both in a SINGLE response:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 1 — CLASSIFY every page
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Decide whether each page is a TAX INVOICE (فاتورة ضريبية) or a continuation
page of one. Focus ONLY on the document TYPE shown by its header/title/footer.

INCLUDE (tax invoice page):
- Header/title explicitly says "Tax Invoice", "فاتورة ضريبية", or a direct equivalent.
- Page is a numbered continuation of such an invoice (e.g. "Page 2 of 3").

EXCLUDE (not a tax invoice) — ALL of the following:
- "ضريبة مقاول" / contractor withholding tax certificate.
- Purchase Orders, Contracts, annexes, SAP accounting docs.
- Delivery notes, packing lists, inspection reports.
- Reports or summaries of any kind — even if they reference invoices or VAT.
- Any page whose title/header is NOT explicitly "فاتورة ضريبية" or "Tax Invoice".

Key rules:
- "ضريبة مقاول" is ALWAYS excluded, even if it mentions invoice numbers or VAT.
- When in doubt, exclude the page.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 2 — EXTRACT structured data for every invoice found
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Group consecutive invoice pages that belong to the same invoice.
For EACH invoice, extract the fields listed below.

CRITICAL OUTPUT RULES:
- ONLY the following fields should have their ACTUAL values:
  • "Invoice" — the actual invoice number as written on the document
  • "Invoice issue date" — the actual date in YYYY-MM-DD format
  • "Seller name" — the actual seller/company name
  • "Buyer name" — the actual buyer/client name
  • "VAT number" (in both seller and buyer) — the actual VAT registration number
- ALL OTHER FIELDS must be answered with ONLY "ok" or "no":
  • "ok" = the field exists and is present on the invoice
  • "no" = the field is missing or not found on the invoice
- SPECIAL RULES:
  • "Invoice number": "ok" if an invoice number exists on the document, "no" if not
  • "Invoiced item VAT rate": "ok" if the rate is 15%, "no" if it's not 15% or missing
  • "Currency": "ok" if the currency is SAR, "no" if it's not SAR or missing
- Invoice type detection: if the invoice explicitly mentions "simplified"
  (or the Arabic "مبسطة"), set "Invoice type" to "simplified".
  Otherwise set it to "standard".
- Do not hallucinate. Do not return null — always "ok" or "no" (except the 4 actual-value fields).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESPONSE FORMAT — strict JSON, nothing else
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return ONLY a JSON object with two keys:

{
  "page_classifications": [
    {"page": 1, "label": "invoice"|"non_invoice", "reason": "brief reason"}
  ],
  "invoices": [
    {
      "_source_pages": [1, 2],
      "Invoice type": "simplified"|"standard",
      "Invoice": "actual invoice number here",
      "Invoice number": "ok"|"no",
      "Invoice issue date": "YYYY-MM-DD",
      "Invoice type transactions": "ok"|"no",
      "Billing reference ID": "ok"|"no",
      "Invoice QR code": "ok"|"no",
      "Supply date": "ok"|"no",
      "Supply end date": "ok"|"no",
      "Reasons for issuance of credit / debit note": "ok"|"no",

      "seller": {
        "Seller name": "actual seller name here",
        "VAT number": "actual VAT number here or no if missing",
        "Other seller ID": "ok"|"no",
        "Street": "ok"|"no",
        "Additional street": "ok"|"no",
        "Building number": "ok"|"no",
        "Additional number": "ok"|"no",
        "City": "ok"|"no",
        "Postal code": "ok"|"no",
        "Province/State": "ok"|"no",
        "District": "ok"|"no",
        "Country code": "ok"|"no"
      },

      "buyer": {
        "Buyer name": "actual buyer name here",
        "VAT number": "actual VAT number here or no if missing",
        "Other buyer ID": "ok"|"no",
        "Street": "ok"|"no",
        "Additional street": "ok"|"no",
        "Building number": "ok"|"no",
        "Additional number": "ok"|"no",
        "City": "ok"|"no",
        "Postal code": "ok"|"no",
        "Province/State": "ok"|"no",
        "District": "ok"|"no",
        "Country code": "ok"|"no"
      },

      "totals": {
        "Total without VAT": "ok"|"no",
        "Total VAT amount": "ok"|"no",
        "Total with VAT": "ok"|"no",
        "Amount due": "ok"|"no",
        "Currency": "ok"|"no"
      },

      "invoice_lines": [
        {
          "Item name": "ok"|"no",
          "Invoiced quantity": "ok"|"no",
          "Invoiced item VAT rate": "ok"|"no",
          "Line net amount": "ok"|"no",
          "Line discount": "ok"|"no",
          "VAT line amount": "ok"|"no",
          "Line amount inclusive VAT": "ok"|"no",
          "Currency": "ok"|"no"
        }
      ]
    }
  ]
}

If no invoices are found, return: {"page_classifications": [...], "invoices": []}
Do NOT wrap the JSON in markdown fences. Return ONLY the JSON object."""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

def build_client() -> genai.Client:
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        sys.exit(
            "No API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY, or add it to .env"
        )
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# JSON cleaning helper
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


# ---------------------------------------------------------------------------
# Single-request: classify + extract
# ---------------------------------------------------------------------------

def classify_and_extract(client, doc: fitz.Document, retries: int = 3) -> dict:
    """Send all pages once and get back classifications + extracted invoice data."""
    parts = []
    for i in range(len(doc)):
        parts.append(f"Page {i + 1}:")
        mat = fitz.Matrix(2, 2)
        pix = doc[i].get_pixmap(matrix=mat)
        parts.append(
            genai_types.Part.from_bytes(data=pix.tobytes("png"), mime_type="image/png")
        )
    parts.append(
        f"Above are {len(doc)} pages. Classify each page and extract structured "
        f"invoice data for every tax invoice found, as described in your instructions."
    )

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=parts,
                config=genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            raw = response.text or ""
            cleaned = clean_json_text(raw)
            result = json.loads(cleaned)
            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object with 'page_classifications' and 'invoices'")
            return result
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                wait = 2 ** attempt
                print(f"  Warning: Attempt {attempt} failed ({exc}). Retrying in {wait}s...")
                time.sleep(wait)

    return {
        "_error": f"Failed after {retries} attempts: {last_error}",
        "page_classifications": [],
        "invoices": [],
    }


# ---------------------------------------------------------------------------
# Process a single PDF
# ---------------------------------------------------------------------------

def process_pdf(input_path: Path, client, verbose: bool = True) -> list[dict]:
    """Send all pages to Gemini in one request, get classifications + invoice JSON."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {input_path.name}")
    print(f"{'=' * 60}")

    doc = fitz.open(str(input_path))
    total_pages = len(doc)

    if verbose:
        print(f"  Sending {total_pages} page(s) to Gemini...", flush=True)

    result = classify_and_extract(client, doc)
    doc.close()

    if "_error" in result:
        print(f"  Error: {result['_error']}")
        return []

    # Print classification summary
    classifications = result.get("page_classifications", [])
    if verbose:
        for c in classifications:
            pg = c.get("page", "?")
            label = c.get("label", "?")
            reason = c.get("reason", "")
            icon = "+" if label == "invoice" else "-"
            print(f"    Page {pg}: [{icon}] {reason}")

    invoices = result.get("invoices", [])
    invoice_pages = set()
    for inv in invoices:
        for p in inv.get("_source_pages", []):
            invoice_pages.add(p)

    print(f"\n  Found {len(invoices)} invoice(s) spanning {len(invoice_pages)}/{total_pages} pages.")

    if verbose:
        for inv in invoices:
            pages = inv.get("_source_pages", [])
            inv_num = inv.get("Invoice", "?")
            inv_type = inv.get("Invoice type", "?")
            print(f"    Invoice #{inv_num} (type: {inv_type}, pages: {pages})")

    return invoices


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Classify and extract ZATCA e-invoice JSON from a PDF using Gemini."
    )
    parser.add_argument("input", help="Input PDF file or folder containing PDFs.")
    parser.add_argument("--out", metavar="FILE", help="Output JSON file path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-page output.")
    args = parser.parse_args()

    client = build_client()
    input_path = Path(args.input)
    verbose = not args.quiet
    all_invoices = []

    if input_path.is_dir():
        pdfs = sorted(input_path.glob("**/*.pdf"))
        if not pdfs:
            sys.exit(f"No PDF files found in: {input_path}")
        for pdf in pdfs:
            invoices = process_pdf(pdf, client, verbose=verbose)
            for inv in invoices:
                inv["_source_file"] = str(pdf)
            all_invoices.extend(invoices)
    else:
        if not input_path.exists():
            sys.exit(f"File not found: {input_path}")
        invoices = process_pdf(input_path, client, verbose=verbose)
        for inv in invoices:
            inv["_source_file"] = str(input_path)
        all_invoices.extend(invoices)

    # Output
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = (input_path / "invoices_extracted.json") if input_path.is_dir() else input_path.with_name(f"{input_path.stem}_extracted.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_invoices, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"Extracted {len(all_invoices)} invoice(s) -> {out_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
