import csv
import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import requests
from pypdf import PdfReader
from google import genai
from google.genai import types

# --- 1. SECRETS & FILE PATHS ---
OPENALEX_API_KEY = os.environ["OPENALEX_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

DATA_DIR = "data"
CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates.csv")
EXTRACTED_LEDGER = os.path.join(DATA_DIR, "extracted_ids_47col.json")
UNAVAILABLE_LEDGER = os.path.join(DATA_DIR, "unavailable_pdfs.json")
MASTER_CSV = os.path.join(DATA_DIR, "ree_leaching_master.csv")
REJECTED_CSV = os.path.join(DATA_DIR, "physics_rejected_47col.csv")
REVIEW_INDEX_CSV = os.path.join(DATA_DIR, "paper_review_index.csv")
REVIEW_INDEX_MD = os.path.join(DATA_DIR, "paper_review_index.md")

TARGET_EXTRACTIONS_PER_RUN = 10   # Stop after 10 actual LLM extractions
MAX_CANDIDATES_TO_SCAN = 60       # Scan up to 60 candidates so dead links never block the queue
MAX_INLINE_PDF_BYTES = 20 * 1024 * 1024
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# --- 2. EXACT FROZEN 47-COLUMN ORDER ---
FROZEN_47_COLUMNS = [
    "Reference_Citation",
    "Journal_DOI_Link",
    "Material_Type",
    "Si_wt_pct",
    "Al_wt_pct",
    "Fe_wt_pct",
    "REE_Element",
    "REE_Feed_Content_ppb",
    "REE_Recovery_pct",
    "Temperature_C",
    "pH_Initial",
    "Lixiviant_Type",
    "Lixiviant_Conc_mol_L",
    "Liquid_Solid_Ratio_mL_g",
    "Stirring_Speed_rpm",
    "Leaching_Time_min",
    "REE_Host_Form",
    "Ca_wt_pct",
    "P_wt_pct",
    "Particle_Size_D50_um",
    "Particle_Size_Cutoff_um",
    "Pretreatment_Type",
    "Additive_Type",
    "Additive_Conc_g_L",
    "Fe_Coextraction_pct",
    "Al_Coextraction_pct",
    "Process_Stage",
    "Source_Locator",
    "Extraction_Notes",
    "Run_ID",
    "Curve_or_Group_ID",
    "Extraction_Provenance",
    "Lixiviant_Conc_As_Reported",
    "Pretreatment_Temp_C",
    "Pretreatment_Time_min",
    "pH_Final",
    "Recovery_Definition",
    "Lixiviant_Class",
    "Extra_Feedstock_KV",
    "Extra_Process_Chem_KV",
    "Extra_Outputs_Selectivity_KV",
    "LLM_Est_Cost_USD_per_kg_Feed",
    "LLM_Dominant_Cost_Driver",
    "LLM_REE_Electronic_Profile",
    "LLM_Ligand_HSAB_Donor_Type",
    "LLM_Dominant_Interaction_Mechanism",
    "LLM_Thermodynamic_Limiting_Factor",
]

NUMERIC_COLUMNS = {
    "Si_wt_pct", "Al_wt_pct", "Fe_wt_pct", "REE_Feed_Content_ppb", "REE_Recovery_pct",
    "Temperature_C", "pH_Initial", "Lixiviant_Conc_mol_L", "Liquid_Solid_Ratio_mL_g",
    "Stirring_Speed_rpm", "Leaching_Time_min", "Ca_wt_pct", "P_wt_pct",
    "Particle_Size_D50_um", "Particle_Size_Cutoff_um", "Additive_Conc_g_L",
    "Fe_Coextraction_pct", "Al_Coextraction_pct", "Pretreatment_Temp_C",
    "Pretreatment_Time_min", "pH_Final", "LLM_Est_Cost_USD_per_kg_Feed",
}

REVIEW_INDEX_HEADERS = [
    "openalex_id", "citation", "year", "waste_type", "title",
    "doi_link", "pdf_link", "openalex_link", "rows_saved",
    "rows_rejected", "engine_used", "status", "processed_utc"
]

EXTRACTION_PROMPT = """You are a senior hydrometallurgy data engineer extracting wet-lab Rare Earth Element (REE) leaching trials for a machine learning dataset.

Return a single JSON object with ONE key: "records", whose value is a list of experimental trial objects.
Extract EVERY distinct experimental leaching run reported in tables and text (including suboptimal baseline runs—do NOT extract only the best condition).
If the paper contains NO explicitly measured leaching recovery percentages (e.g., it only assumes 100% dissolution for ICP analytical digestion, or is a review paper), return {"records": []}.

STRICT UNIT & FIELD RULES:
- Use null (JSON null) whenever a numeric value is not reported. NEVER invent or guess unreported numbers.
- Temperature_C: Celsius (convert K -> C; room temperature = 25).
- Leaching_Time_min: minutes (convert hours * 60).
- Lixiviant_Conc_mol_L: molarity in mol/L (M). Also preserve exact original text in Lixiviant_Conc_As_Reported (e.g., "2.0 M HCl" or "10 wt% H2SO4").
- Liquid_Solid_Ratio_mL_g: Liquid-to-Solid ratio in mL/g (convert pulp density: 50 g/L -> 20 mL/g; 1:10 g/mL -> 10 mL/g).
- REE_Feed_Content_ppb: convert ppm (mg/kg) * 1000, or wt% * 10000000.
- pH_Initial and pH_Final: LEACHING stage pH ONLY (never downstream precipitation or solvent extraction pH).
- Source_Locator: exact table, figure, or section reference so a human reviewer can verify the row in 10 seconds (e.g., "Table 2, Row 4" or "Section 3.2, Fig. 3").
- is_explicit_measurement: boolean (true ONLY if recovery % is explicitly measured/reported; false if merely implied/assumed complete dissolution).
- Extra_Feedstock_KV, Extra_Process_Chem_KV, Extra_Outputs_Selectivity_KV: semicolon-separated key=value pairs for extra details, or "" if none.

COLUMNS 42-47 (TECHNO-ECONOMIC & ELECTRONIC/INTERACTION ESTIMATES — ZERO TARGET LEAKAGE):
For each row, estimate relative consumable cost and chemical descriptors using ONLY input conditions (NEVER divide cost by REE_Recovery_pct):
- LLM_Est_Cost_USD_per_kg_Feed: Numeric float estimating batch consumable cost normalized per 1 kg of dry solid feedstock using these FIXED reference prices: inorganic mineral acids = $0.20/kg active acid; organic acids & chelating additives = $2.50/kg; salts = $0.30/kg; industrial electricity (heating + roasting + ultrasound) = $0.10/kWh.
- LLM_Dominant_Cost_Driver: Choose ONE exact token: Primary_Acid, Chelating_or_Additive, Leaching_Heating, Thermal_Pretreatment, Agitation_or_Ultrasound.
- LLM_REE_Electronic_Profile: Oxidation state, 4f configuration, and class (e.g., 4f3_Nd3+_LREE_hard_acid, 4f1_Ce3+/Ce4+_redox_active, 4f7_Gd3+_half_filled_HREE, Mixed_4f_TREE).
- LLM_Ligand_HSAB_Donor_Type: Choose ONE exact token: Hard_O_donor, Monodentate_Halide, Borderline_N_donor, Mixed_O_N_chelator, Ionic_Liquid_or_DES, Bioleach_Metabolite_Mix.
- LLM_Dominant_Interaction_Mechanism: Choose ONE exact token: Proton_Attack_Dissolution, Reductive_Leaching, Oxidative_Leaching, Fe_Chelation_Masking, Ion_Exchange_Desorption, Silica_Gelation_Inhibition.
- LLM_Thermodynamic_Limiting_Factor: Choose ONE exact token: Acid_Concentration, Temperature_Kinetics, HCl_Volatilization_Loss, Silica_Passivation, Refractory_Lattice, Mass_Transfer_Mixing.

REQUIRED JSON OBJECT KEYS FOR EACH ITEM IN "records":
{
  "records": [
    {
      "Material_Type": "string",
      "Si_wt_pct": null,
      "Al_wt_pct": null,
      "Fe_wt_pct": null,
      "REE_Element": "Nd",
      "REE_Feed_Content_ppb": null,
      "REE_Recovery_pct": 85.4,
      "Temperature_C": 60.0,
      "pH_Initial": null,
      "Lixiviant_Type": "HCl",
      "Lixiviant_Conc_mol_L": 2.0,
      "Liquid_Solid_Ratio_mL_g": 20.0,
      "Stirring_Speed_rpm": 400.0,
      "Leaching_Time_min": 60.0,
      "REE_Host_Form": "Nd2Fe14B_alloy",
      "Ca_wt_pct": null,
      "P_wt_pct": null,
      "Particle_Size_D50_um": null,
      "Particle_Size_Cutoff_um": 75.0,
      "Pretreatment_Type": "Demagnetization_Milling",
      "Additive_Type": "None",
      "Additive_Conc_g_L": null,
      "Fe_Coextraction_pct": null,
      "Al_Coextraction_pct": null,
      "Process_Stage": "Direct_Leaching",
      "Source_Locator": "Table 2, Row 1",
      "Extraction_Notes": "concise note",
      "Curve_or_Group_ID": "Temp_Series_1",
      "Lixiviant_Conc_As_Reported": "2.0 M HCl",
      "Pretreatment_Temp_C": null,
      "Pretreatment_Time_min": null,
      "pH_Final": null,
      "Recovery_Definition": "Leaching_Efficiency_pct",
      "Lixiviant_Class": "Inorganic_Mineral_Acid",
      "Extra_Feedstock_KV": "",
      "Extra_Process_Chem_KV": "",
      "Extra_Outputs_Selectivity_KV": "",
      "LLM_Est_Cost_USD_per_kg_Feed": 0.45,
      "LLM_Dominant_Cost_Driver": "Primary_Acid",
      "LLM_REE_Electronic_Profile": "4f3_Nd3+_LREE_hard_acid",
      "LLM_Ligand_HSAB_Donor_Type": "Monodentate_Halide",
      "LLM_Dominant_Interaction_Mechanism": "Proton_Attack_Dissolution",
      "LLM_Thermodynamic_Limiting_Factor": "Acid_Concentration",
      "is_explicit_measurement": true
    }
  ]
}
"""


def to_float(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "na", "n/a", "nr", "nd", "-", "nan"}:
        return None
    s = s.replace(",", "")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else None


def parse_llm_json(raw_text: str) -> list[dict]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    data = json.loads(txt)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        recs = data.get("records", [])
        return [x for x in recs if isinstance(x, dict)]
    return []


def check_physics(row: dict, is_explicit: bool) -> tuple[bool, str]:
    if not is_explicit:
        return False, "implied_not_explicitly_measured"
    rec_pct = row.get("REE_Recovery_pct")
    if rec_pct is None or not (0.0 <= rec_pct <= 100.0):
        return False, f"invalid_recovery_pct={rec_pct}"
    temp = row.get("Temperature_C")
    if temp is not None and not (-10.0 <= temp <= 350.0):
        return False, f"unphysical_temp_C={temp}"
    t_min = row.get("Leaching_Time_min")
    if t_min is not None and not (0.0 < t_min <= 43200.0):
        return False, f"unphysical_time_min={t_min}"
    conc = row.get("Lixiviant_Conc_mol_L")
    if conc is not None and not (0.0 <= conc <= 20.0):
        return False, f"unphysical_conc_M={conc}"
    ls = row.get("Liquid_Solid_Ratio_mL_g")
    if ls is not None and not (0.5 <= ls <= 2000.0):
        return False, f"unphysical_LS_mL_g={ls}"
    ph = row.get("pH_Initial")
    if ph is not None and not (-2.0 <= ph <= 14.0):
        return False, f"unphysical_pH_initial={ph}"
    cost = row.get("LLM_Est_Cost_USD_per_kg_Feed")
    if cost is not None and cost < 0.0:
        return False, f"negative_cost={cost}"
    return True, "ok"


def fetch_pdf_bytes(openalex_id: str, publisher_pdf_url: str, doi: str) -> tuple[bytes | None, str]:
    urls_to_try = []
    if publisher_pdf_url:
        urls_to_try.append(("publisher_direct", publisher_pdf_url, 15))
    urls_to_try.append(("openalex_cache", f"[https://content.openalex.org/works/](https://content.openalex.org/works/){openalex_id}.pdf?api_key={OPENALEX_API_KEY}", 25))

    # Also query live OpenAlex work metadata if stored pdf_url was empty
    if not publisher_pdf_url:
        try:
            meta_r = requests.get(
                f"[https://api.openalex.org/works/](https://api.openalex.org/works/){openalex_id}",
                params={"select": "best_oa_location,open_access", "api_key": OPENALEX_API_KEY},
                timeout=10,
            )
            if meta_r.status_code == 200:
                m = meta_r.json()
                live_pdf = (m.get("best_oa_location") or {}).get("pdf_url") or (m.get("open_access") or {}).get("oa_url")
                if live_pdf and live_pdf.endswith(".pdf"):
                    urls_to_try.insert(0, ("openalex_live_loc", live_pdf, 15))
        except Exception:
            pass

    for tier, url, t_out in urls_to_try:
        try:
            r = requests.get(url, headers=HEADERS, timeout=t_out, allow_redirects=True)
            if r.status_code == 200 and r.content[:5] == b"%PDF-" and len(r.content) <= MAX_INLINE_PDF_BYTES:
                return r.content, tier
        except Exception:
            pass
    return None, "unavailable"


def pdf_bytes_to_text(pdf_bytes: bytes, max_chars: int = 18000) -> str:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        chunks = []
        total = 0
        for page in reader.pages:
            t = page.extract_text() or ""
            chunks.append(t)
            total += len(t)
            if total >= max_chars:
                break
        return " ".join(" ".join(chunks).split())[:max_chars]
    except Exception:
        return ""


def fetch_grobid_text(openalex_id: str, max_chars: int = 18000) -> str:
    xml_url = f"[https://content.openalex.org/works/](https://content.openalex.org/works/){openalex_id}.grobid-xml?api_key={OPENALEX_API_KEY}"
    try:
        r = requests.get(xml_url, timeout=20)
        if r.status_code != 200:
            return ""
        root = ET.fromstring(r.content)
        plain = " ".join(" ".join(root.itertext()).split())
        return plain[:max_chars]
    except Exception:
        return ""


def extract_with_gemini(pdf_bytes: bytes | None, plain_text: str) -> tuple[list[dict], str]:
    client = genai.Client(api_key=GEMINI_API_KEY)
    contents = (
        [types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), EXTRACTION_PROMPT]
        if pdf_bytes
        else [f"{EXTRACTION_PROMPT}\n\nPAPER TEXT:\n{plain_text}"]
    )
    mode_tag = "PDF" if pdf_bytes else "TXT"

    for model_id in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        for attempt in range(2):  # 1 retry on transient 503 overload
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                return parse_llm_json(resp.text), f"Auto_GitHub_{model_id}_{mode_tag}"
            except Exception as e:
                err_str = str(e)
                print(f"    [WARN] {model_id} (try {attempt+1}) failed: {err_str[:140]}")
                if "503" in err_str and attempt == 0:
                    time.sleep(8)
                    continue
                break
    return [], ""


def extract_with_groq(plain_text: str) -> tuple[list[dict], str]:
    if not GROQ_API_KEY or not plain_text:
        return [], ""

    for model_id in ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]:
        try:
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": plain_text[:16000]},
                ],
            }
            resp = requests.post(
                "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json=payload,
                timeout=50,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            clean_name = model_id.split("/")[-1]
            return parse_llm_json(raw), f"Auto_GitHub_Groq_{clean_name}_TXT"
        except Exception as e:
            print(f"    [WARN] Groq {model_id} failed: {str(e)[:140]}")
    return [], ""


def append_review_index(entry: dict):
    csv_exists = os.path.exists(REVIEW_INDEX_CSV)
    with open(REVIEW_INDEX_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_INDEX_HEADERS)
        if not csv_exists:
            w.writeheader()
        w.writerow(entry)

    with open(REVIEW_INDEX_CSV, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    lines = [
        "# Automated Paper Verification Index",
        "",
        "Click any link below to open the original paper and verify its extracted rows in `data/ree_leaching_master.csv`.",
        "",
        "| # | Citation | Waste Type | Title | Paper Links | Saved Rows | Rejected | Engine | Status |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for i, r in enumerate(all_rows, 1):
        safe_title = (r["title"] or "").replace("|", "-")[:80]
        links = []
        if r["doi_link"]:
            links.append(f"[DOI]({r['doi_link']})")
        if r["pdf_link"]:
            links.append(f"[PDF]({r['pdf_link']})")
        if r["openalex_link"]:
            links.append(f"[OpenAlex]({r['openalex_link']})")
        link_str = " · ".join(links) if links else "N/A"
        lines.append(
            f"| {i} | **{r['citation']}** | {r['waste_type']} | {safe_title} | {link_str} "
            f"| {r['rows_saved']} | {r['rows_rejected']} | `{r['engine_used']}` | {r['status']} |"
        )

    with open(REVIEW_INDEX_MD, "w", encoding="utf-8") as mf:
        mf.write("\n".join(lines) + "\n")


def load_json_set(path: str) -> set[str]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_json_set(path: str, data: set[str]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(data), f, indent=2)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CANDIDATES_PATH):
        print("No data/candidates.csv found yet.")
        return

    extracted_ids = load_json_set(EXTRACTED_LEDGER)
    unavailable_ids = load_json_set(UNAVAILABLE_LEDGER)

    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        candidates = list(csv.DictReader(f))

    pending = [
        c for c in candidates
        if c["openalex_id"] not in extracted_ids and c["openalex_id"] not in unavailable_ids
    ]
    print(f"Pending eligible papers: {len(pending)} (scanning up to {MAX_CANDIDATES_TO_SCAN} to extract {TARGET_EXTRACTIONS_PER_RUN}).")
    if not pending:
        return

    master_new = not os.path.exists(MASTER_CSV)
    rej_new = not os.path.exists(REJECTED_CSV)
    extracted_this_run = 0
    dead_this_run = 0

    for paper in pending[:MAX_CANDIDATES_TO_SCAN]:
        if extracted_this_run >= TARGET_EXTRACTIONS_PER_RUN:
            break

        oa_id = paper["openalex_id"]
        citation = paper.get("citation") or f"OpenAlex_{oa_id}, {paper.get('year', 'n.d.')}"
        doi_link = paper.get("doi") or ""
        pdf_link = paper.get("pdf_url") or ""
        oa_link = f"[https://openalex.org/](https://openalex.org/){oa_id}"

        pdf_bytes, pdf_tier = fetch_pdf_bytes(oa_id, pdf_link, doi_link)
        plain_text = ""
        if pdf_bytes:
            plain_text = pdf_bytes_to_text(pdf_bytes)
        else:
            plain_text = fetch_grobid_text(oa_id)

        # If neither PDF nor XML exists on the open web, park it in unavailable_pdfs.json so it stops blocking!
        if not pdf_bytes and len(plain_text) < 200:
            dead_this_run += 1
            unavailable_ids.add(oa_id)
            save_json_set(UNAVAILABLE_LEDGER, unavailable_ids)
            continue

        print(f"\n--> [{extracted_this_run+1}/{TARGET_EXTRACTIONS_PER_RUN}] Extracting {oa_id} ({citation}) via {pdf_tier or 'grobid_xml'}...")

        raw_records, provenance = extract_with_gemini(pdf_bytes, plain_text)
        if not provenance and plain_text:
            raw_records, provenance = extract_with_groq(plain_text)

        if not provenance:
            print("    [RATE-LIMIT] All free APIs busy right now. Stopping batch cleanly; will resume next run.")
            break

        saved_count, rej_count = 0, 0
        with open(MASTER_CSV, "a", newline="", encoding="utf-8") as mf, \
             open(REJECTED_CSV, "a", newline="", encoding="utf-8") as rf:
            m_writer = csv.DictWriter(mf, fieldnames=FROZEN_47_COLUMNS)
            r_writer = csv.DictWriter(rf, fieldnames=FROZEN_47_COLUMNS + ["Reject_Reason"])
            if master_new:
                m_writer.writeheader()
                master_new = False
            if rej_new:
                r_writer.writerow(FROZEN_47_COLUMNS + ["Reject_Reason"])
                rej_new = False

            for idx, raw in enumerate(raw_records, 1):
                is_explicit = bool(raw.get("is_explicit_measurement", True))
                row = {}
                for col in FROZEN_47_COLUMNS:
                    if col == "Reference_Citation":
                        row[col] = citation
                    elif col == "Journal_DOI_Link":
                        row[col] = doi_link or oa_link
                    elif col == "Run_ID":
                        row[col] = f"{oa_id}_R{idx:02d}"
                    elif col == "Extraction_Provenance":
                        row[col] = provenance
                    elif col in NUMERIC_COLUMNS:
                        row[col] = to_float(raw.get(col))
                    else:
                        val = raw.get(col)
                        if col == "Material_Type" and not val:
                            val = paper.get("waste_type", "")
                        row[col] = "" if val is None else str(val).replace("\n", " ").strip()

                ok, reason = check_physics(row, is_explicit)
                if ok:
                    m_writer.writerow(row)
                    saved_count += 1
                else:
                    row["Reject_Reason"] = reason
                    r_writer.writerow(row)
                    rej_count += 1

        append_review_index({
            "openalex_id": oa_id,
            "citation": citation,
            "year": paper.get("year", ""),
            "waste_type": paper.get("waste_type", ""),
            "title": paper.get("title", ""),
            "doi_link": doi_link,
            "pdf_link": pdf_link,
            "openalex_link": oa_link,
            "rows_saved": saved_count,
            "rows_rejected": rej_count,
            "engine_used": provenance,
            "status": "Extracted" if saved_count > 0 else "No_Valid_Leaching_Rows",
            "processed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        })

        extracted_ids.add(oa_id)
        save_json_set(EXTRACTED_LEDGER, extracted_ids)
        extracted_this_run += 1
        print(f"    DONE ({provenance}): +{saved_count} verified 47-col rows | {rej_count} rejected.")
        time.sleep(13)  # Respects 5 RPM free-tier limit

    print(f"\nSUMMARY: Extracted {extracted_this_run} real papers | Archived {dead_this_run} unavailable PDF links.")


if __name__ == "__main__":
    main()
