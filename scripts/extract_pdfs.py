import csv
import json
import os
import time
import xml.etree.ElementTree as ET
import requests
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- 1. CONFIG & SECRETS FROM PROCESS RAM ---
OPENALEX_API_KEY = os.environ["OPENALEX_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

DATA_DIR = "data"
CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates.csv")
EXTRACTED_LEDGER = os.path.join(DATA_DIR, "extracted_ids.json")
MASTER_CSV = os.path.join(DATA_DIR, "ree_leaching_master.csv")
REJECTED_CSV = os.path.join(DATA_DIR, "physics_rejected.csv")

MAX_PAPERS_PER_RUN = 5          # Keeps free-tier quotas safe & runs fast
MAX_INLINE_PDF_BYTES = 20 * 1024 * 1024  # 20 MB Gemini inline limit
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; REE-Research-Harvester/1.0)"}


# --- 2. STRICT HYDROMETALLURGY EXTRACTION SCHEMA ---
class LeachingRecord(BaseModel):
    target_ree: str = Field(description="Element symbol (e.g., Nd, Dy, Pr, La, Ce, Y) or Total_REE")
    lixiviant: str = Field(description="Leaching agent formula/name (e.g., HCl, HNO3, H2SO4, Citric_Acid, DES)")
    acid_conc_M: float | None = Field(default=None, description="Lixiviant concentration in mol/L (M). Null if not stated")
    temp_C: float | None = Field(default=None, description="Leaching temperature in Celsius (convert K to C; room temp = 25)")
    time_min: float | None = Field(default=None, description="Leaching residence time in minutes (convert hours * 60)")
    ls_ratio_mL_g: float | None = Field(
        default=None,
        description="Liquid-to-Solid ratio in mL/g. Convert S/L (e.g., 10 g/L -> 100 mL/g; 1:20 g/mL -> 20 mL/g)"
    )
    leaching_pH: float | None = Field(default=None, description="Leaching pH ONLY (ignore precipitation/separation pH)")
    pretreatment: str = Field(description="Pretreatment method (e.g., None, Roasting_800C, Alkali_Fusion, Demagnetization)")
    extraction_efficiency_pct: float = Field(description="Measured REE leaching efficiency / recovery in % (0 to 100)")
    source_evidence: str = Field(description="Exact table/section in paper (e.g., 'Table 2, row 3' or 'Section 3.1')")


class PaperExtraction(BaseModel):
    records: list[LeachingRecord]


EXTRACTION_PROMPT = (
    "You are a senior hydrometallurgy data engineer extracting experimental wet-lab "
    "Rare Earth Element (REE) leaching runs for machine learning training.\n\n"
    "RULES:\n"
    "1. Extract EVERY distinct experimental run reported in tables and text—including "
    "suboptimal baseline runs, NOT just the single best condition.\n"
    "2. Standardize ALL units: temperature -> Celsius, time -> minutes, concentration -> mol/L (M), "
    "and liquid-to-solid ratio -> mL/g (e.g., 50 g/L pulp density = 20 mL/g).\n"
    "3. Capture LEACHING parameters only; ignore downstream solvent extraction or precipitation stages.\n"
    "4. Never guess missing numbers—return null for unreported inputs.\n"
    "5. If the paper reports no quantitative leaching efficiency percentages, return an empty list."
)


# --- 3. TWO-TIER PDF FETCHER WITH MAGIC-BYTE CHECK ---
def fetch_pdf_bytes(openalex_id: str, publisher_pdf_url: str) -> tuple[bytes | None, str]:
    # Tier 1: Direct publisher OA link ($0 OpenAlex budget)
    if publisher_pdf_url:
        try:
            r = requests.get(publisher_pdf_url, headers=HEADERS, timeout=25)
            if r.status_code == 200 and r.content[:5] == b"%PDF-" and len(r.content) <= MAX_INLINE_PDF_BYTES:
                return r.content, "publisher_direct"
        except Exception:
            pass

    # Tier 2: OpenAlex cleaned full-text PDF cache (~$0.01 of $1/day free budget)
    oa_url = f"https://content.openalex.org/works/{openalex_id}.pdf?api_key={OPENALEX_API_KEY}"
    try:
        r = requests.get(oa_url, headers=HEADERS, timeout=35)
        if r.status_code == 200 and r.content[:5] == b"%PDF-" and len(r.content) <= MAX_INLINE_PDF_BYTES:
            return r.content, "openalex_cache"
    except Exception as e:
        print(f"  [WARN] OpenAlex PDF fetch failed for {openalex_id}: {e}")

    return None, "unavailable"


# --- 4. PRIMARY EXTRACTOR: GEMINI 3.8 FLASH NATIVE PDF VISION ---
def extract_with_gemini_pdf(pdf_bytes: bytes) -> list[LeachingRecord]:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            EXTRACTION_PROMPT,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PaperExtraction,
            temperature=0.0,
        ),
    )
    parsed = response.parsed or PaperExtraction.model_validate_json(response.text)
    return parsed.records


# --- 5. FALLBACK EXTRACTOR: GROBID XML + GROQ FREE TIER (ZERO EXTRA SDK) ---
def extract_with_groq_fallback(openalex_id: str) -> list[LeachingRecord]:
    if not GROQ_API_KEY:
        return []

    xml_url = f"https://content.openalex.org/works/{openalex_id}.grobid-xml?api_key={OPENALEX_API_KEY}"
    r = requests.get(xml_url, timeout=30)
    if r.status_code != 200:
        return []

    root = ET.fromstring(r.content)
    plain_text = " ".join(" ".join(root.itertext()).split())
    # Trim to ~16,000 chars (~4,000 tokens) to stay safely below Groq free-tier 8K TPM
    trimmed_text = plain_text[:16000]

    schema_hint = json.dumps(PaperExtraction.model_json_schema())
    payload = {
        "model": "qwen/qwen3.8-27b",
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": f"{EXTRACTION_PROMPT}\nOutput strict JSON matching: {schema_hint}"},
            {"role": "user", "content": trimmed_text},
        ],
    }
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json=payload,
        timeout=45,
    )
    resp.raise_for_status()
    raw_json = resp.json()["choices"][0]["message"]["content"]
    return PaperExtraction.model_validate_json(raw_json).records


# --- 6. DETERMINISTIC HYDROMETALLURGICAL PHYSICS GATE ---
def check_physics(rec: LeachingRecord) -> tuple[bool, str]:
    if not (0.0 <= rec.extraction_efficiency_pct <= 100.0):
        return False, f"impossible_yield={rec.extraction_efficiency_pct}"
    if rec.temp_C is not None and not (-10.0 <= rec.temp_C <= 350.0):
        return False, f"unphysical_temp_C={rec.temp_C}"
    if rec.time_min is not None and not (0.0 < rec.time_min <= 43200.0):
        return False, f"unphysical_time_min={rec.time_min}"
    if rec.acid_conc_M is not None and not (0.0 <= rec.acid_conc_M <= 20.0):
        return False, f"unphysical_conc_M={rec.acid_conc_M}"
    if rec.ls_ratio_mL_g is not None and not (0.5 <= rec.ls_ratio_mL_g <= 2000.0):
        return False, f"unphysical_ls_ratio={rec.ls_ratio_mL_g}"
    if rec.leaching_pH is not None and not (-2.0 <= rec.leaching_pH <= 14.0):
        return False, f"unphysical_pH={rec.leaching_pH}"
    return True, "ok"


# --- 7. MAIN WORKER LOOP WITH PER-PAPER CHECKPOINTING ---
def main():
    if not os.path.exists(CANDIDATES_PATH):
        print("No data/candidates.csv found yet. Run discover_and_triage.py first.")
        return

    extracted_ids: set[str] = set()
    if os.path.exists(EXTRACTED_LEDGER):
        with open(EXTRACTED_LEDGER, "r", encoding="utf-8") as f:
            extracted_ids = set(json.load(f))

    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        candidates = list(csv.DictReader(f))

    pending = [c for c in candidates if c["openalex_id"] not in extracted_ids]
    print(f"Found {len(pending)} pending candidate papers. Processing up to {MAX_PAPERS_PER_RUN} this run...")

    if not pending:
        print("All candidates already extracted!")
        return

    master_headers = [
        "openalex_id", "doi", "year", "waste_type", "target_ree", "lixiviant",
        "acid_conc_M", "temp_C", "time_min", "ls_ratio_mL_g", "leaching_pH",
        "pretreatment", "extraction_efficiency_pct", "source_evidence", "extractor_engine"
    ]
    master_exists = os.path.exists(MASTER_CSV)
    rejected_exists = os.path.exists(REJECTED_CSV)

    total_clean, total_rejected = 0, 0

    for paper in pending[:MAX_PAPERS_PER_RUN]:
        oa_id = paper["openalex_id"]
        print(f"\n--> Extracting {oa_id} | {paper['title'][:70]}...")

        pdf_bytes, source_tier = fetch_pdf_bytes(oa_id, paper.get("pdf_url", ""))
        engine_used = ""
        records: list[LeachingRecord] = []

        if pdf_bytes:
            print(f"    Downloaded {len(pdf_bytes)/1024:.1f} KB PDF via [{source_tier}]")
            try:
                records = extract_with_gemini_pdf(pdf_bytes)
                engine_used = "gemini-3.8-flash-pdf"
            except Exception as e:
                print(f"    [FALLBACK] Gemini failed ({e}). Switching to OpenAlex XML + Groq...")
                try:
                    records = extract_with_groq_fallback(oa_id)
                    engine_used = "groq-qwen3.8-27b-xml"
                except Exception as ge:
                    print(f"    [ERROR] Groq fallback also failed: {ge}")
                    continue  # Do not mark as extracted so next run retries
        else:
            print("    No valid PDF <20MB available; trying OpenAlex GROBID XML + Groq...")
            try:
                records = extract_with_groq_fallback(oa_id)
                engine_used = "groq-qwen3.8-27b-xml"
            except Exception as ge:
                print(f"    [SKIP] Could not fetch PDF or XML: {ge}")
                extracted_ids.add(oa_id)
                with open(EXTRACTED_LEDGER, "w", encoding="utf-8") as lf:
                    json.dump(sorted(extracted_ids), lf, indent=2)
                continue

        paper_clean, paper_rej = 0, 0
        with open(MASTER_CSV, "a", newline="", encoding="utf-8") as mf, \
             open(REJECTED_CSV, "a", newline="", encoding="utf-8") as rf:
            m_writer = csv.writer(mf)
            r_writer = csv.writer(rf)
            if not master_exists:
                m_writer.writerow(master_headers)
                master_exists = True
            if not rejected_exists:
                r_writer.writerow(master_headers + ["reject_reason"])
                rejected_exists = True

            for rec in records:
                ok, reason = check_physics(rec)
                row = [
                    oa_id, paper["doi"], paper["year"], paper["waste_type"],
                    rec.target_ree, rec.lixiviant, rec.acid_conc_M, rec.temp_C,
                    rec.time_min, rec.ls_ratio_mL_g, rec.leaching_pH,
                    rec.pretreatment, rec.extraction_efficiency_pct,
                    rec.source_evidence, engine_used
                ]
                if ok:
                    m_writer.writerow(row)
                    paper_clean += 1
                else:
                    r_writer.writerow(row + [reason])
                    paper_rej += 1

        # Checkpoint immediately after this paper completes
        extracted_ids.add(oa_id)
        with open(EXTRACTED_LEDGER, "w", encoding="utf-8") as lf:
            json.dump(sorted(extracted_ids), lf, indent=2)

        total_clean += paper_clean
        total_rejected += paper_rej
        print(f"    Saved {paper_clean} physics-verified rows ({paper_rej} rejected) via {engine_used}.")
        time.sleep(6)  # Respect free-tier RPM spacing

    print(f"\nRUN COMPLETE: +{total_clean} verified ML rows | {total_rejected} physics-rejected rows.")


if __name__ == "__main__":
    main()
