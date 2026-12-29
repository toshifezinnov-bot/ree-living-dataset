import csv
import json
import os
from typing import Literal
import requests
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

OPENALEX_API_KEY = os.environ["OPENALEX_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

DATA_DIR = "data"
LEDGER_PATH = os.path.join(DATA_DIR, "processed_dois.json")
CURSOR_PATH = os.path.join(DATA_DIR, "openalex_cursor.json")
CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates.csv")
CANDIDATE_HEADERS = [
    "openalex_id", "citation", "doi", "year", "waste_type", "title", "pdf_url", "reason"
]


class PaperDecision(BaseModel):
    index: int = Field(description="Paper number from the input list")
    keep: bool = Field(
        description=(
            "True ONLY if primary wet-lab experimental REE leaching/extraction from "
            "secondary waste with quantitative leaching efficiencies/parameters. "
            "False for review papers, geology/characterization-only, analytical digestion-only, "
            "pure DFT/simulation, or nanomaterial synthesis."
        )
    )
    waste_type: Literal[
        "NdFeB_Magnet",
        "Coal_Fly_Ash",
        "Red_Mud",
        "Mine_Tailings",
        "Phosphogypsum",
        "Electronic_Waste",
        "Other_Secondary_Waste",
        "Not_Applicable",
    ]
    reason: str = Field(description="One concise sentence explaining why kept or rejected")


class BatchTriageResult(BaseModel):
    decisions: list[PaperDecision]


def reconstruct_abstract(inv_index: dict | None) -> str:
    if not inv_index:
        return ""
    max_pos = max((pos for positions in inv_index.values() for pos in positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words)


def build_citation(work: dict) -> str:
    year = work.get("publication_year") or "n.d."
    authorships = work.get("authorships") or []
    surnames = []
    for a in authorships[:3]:
        name = (a.get("author") or {}).get("display_name") or ""
        parts = name.strip().split()
        if parts:
            surnames.append(parts[-1])

    if not surnames:
        work_id = (work.get("id") or "").split("/")[-1]
        return f"OpenAlex_{work_id}, {year}"
    if len(authorships) == 1:
        return f"{surnames[0]}, {year}"
    if len(authorships) == 2 and len(surnames) >= 2:
        return f"{surnames[0]} & {surnames[1]}, {year}"
    return f"{surnames[0]} et al., {year}"


def ensure_candidate_headers():
    if not os.path.exists(CANDIDATES_PATH):
        return
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fields = reader.fieldnames or []
        if old_fields == CANDIDATE_HEADERS:
            return
        old_rows = list(reader)

    with open(CANDIDATES_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_HEADERS)
        writer.writeheader()
        for r in old_rows:
            oa_id = r.get("openalex_id", "")
            yr = r.get("year", "n.d.")
            writer.writerow({
                "openalex_id": oa_id,
                "citation": r.get("citation") or f"OpenAlex_{oa_id}, {yr}",
                "doi": r.get("doi", ""),
                "year": yr,
                "waste_type": r.get("waste_type", ""),
                "title": r.get("title", ""),
                "pdf_url": r.get("pdf_url", ""),
                "reason": r.get("reason", ""),
            })


def load_cursor_state() -> dict:
    if os.path.exists(CURSOR_PATH):
        with open(CURSOR_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"next_cursor": "*", "pages_scanned": 0}


def save_cursor_state(state: dict):
    with open(CURSOR_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def fetch_openalex_page(cursor: str, limit: int = 50) -> tuple[list[dict], str | None, float, int]:
    url = "https://api.openalex.org/works"
    params = {
        "search.title_and_abstract": (
            '("rare earth" OR REE OR REEs OR lanthanide OR neodymium OR praseodymium '
            'OR dysprosium OR terbium OR samarium OR cerium OR lanthanum OR europium '
            'OR gadolinium OR yttrium OR scandium) '
            'AND (leaching OR bioleaching OR hydrometallurgy OR dissolution OR "acid extraction") '
            'AND (secondary OR waste OR recycling OR "fly ash" OR "red mud" OR "bauxite residue" '
            'OR NdFeB OR magnet OR tailings OR phosphogypsum OR "e-waste" OR WEEE '
            'OR slag OR sludge OR phosphor OR catalyst OR battery OR NiMH OR spent OR scrap)'
        ),
        "filter": "is_oa:true,has_abstract:true,has_content.pdf:true,type:article,publication_year:>2006",
        "select": "id,doi,title,publication_year,authorships,best_oa_location,abstract_inverted_index",
        "sort": "publication_date:desc",
        "per_page": limit,
        "cursor": cursor,
        "api_key": OPENALEX_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=30)

    # Self-heal if a saved cursor expires (HTTP 400): reset cleanly to '*'
    if resp.status_code == 400 and cursor != "*":
        print("Saved cursor expired; resetting to '*' from newest papers...")
        params["cursor"] = "*"
        resp = requests.get(url, params=params, timeout=30)

    resp.raise_for_status()
    payload = resp.json()
    meta = payload.get("meta") or {}
    return (
        payload.get("results", []),
        meta.get("next_cursor"),
        meta.get("cost_usd", 0.0),
        meta.get("count", 0),
    )


def batch_triage_with_gemini(papers: list[dict]) -> list[PaperDecision]:
    client = genai.Client(api_key=GEMINI_API_KEY)
    formatted_items = [
        f"[{i}] TITLE: {p['title']}\nABSTRACT: {p['abstract'][:1500]}"
        for i, p in enumerate(papers)
    ]
    prompt = (
        "You are a senior hydrometallurgy Principal Investigator filtering papers "
        "for a machine learning dataset predicting Rare Earth Element (REE) leaching "
        "efficiency (%) from secondary wastes.\n\n"
        "Classify EVERY paper below. Keep ONLY primary wet-lab experimental leaching "
        "studies that explicitly measure extraction/leaching recovery (%) across experimental conditions. "
        "Reject review papers, analytical digestion-only papers, geology/characterization-only papers, "
        "and pure simulations.\n\n"
        + "\n\n---\n\n".join(formatted_items)
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchTriageResult,
            temperature=0.0,
        ),
    )
    parsed = response.parsed or BatchTriageResult.model_validate_json(response.text)
    return parsed.decisions


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    ensure_candidate_headers()

    if os.path.exists(LEDGER_PATH):
        with open(LEDGER_PATH, "r", encoding="utf-8") as f:
            processed_ids: set[str] = set(json.load(f))
    else:
        processed_ids = set()

    cursor_state = load_cursor_state()
    current_cursor = cursor_state.get("next_cursor") or "*"

    # Walk up to 2 pages per run if Page 1 was already seen, so every run finds fresh papers
    new_papers = []
    for _ in range(2):
        raw_works, next_cursor, query_cost, total_matching = fetch_openalex_page(current_cursor, limit=50)
        cursor_state["pages_scanned"] = cursor_state.get("pages_scanned", 0) + 1
        print(
            f"OpenAlex page #{cursor_state['pages_scanned']}: fetched {len(raw_works)} of "
            f"{total_matching} total matching OA papers (cost: ${query_cost:.5f})"
        )

        # Save next bookmark (or wrap back to '*' once entire archive is scanned)
        current_cursor = next_cursor if next_cursor else "*"
        cursor_state["next_cursor"] = current_cursor
        save_cursor_state(cursor_state)

        for w in raw_works:
            work_id = (w.get("id") or "").split("/")[-1]
            unique_key = (w.get("doi") or work_id).lower().strip()
            if not unique_key or unique_key in processed_ids:
                continue

            abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
            if len(abstract) < 80:
                continue

            oa_loc = w.get("best_oa_location") or {}
            new_papers.append({
                "unique_key": unique_key,
                "openalex_id": work_id,
                "citation": build_citation(w),
                "doi": w.get("doi") or "",
                "year": w.get("publication_year") or "",
                "title": (w.get("title") or "").replace("\n", " ").strip(),
                "pdf_url": oa_loc.get("pdf_url") or "",
                "abstract": abstract,
            })

        if new_papers or not next_cursor:
            break

    if not new_papers:
        print("No unseen papers found on these pages. Cursor has advanced for the next run.")
        return

    print(f"Triaging {len(new_papers)} unseen papers via Gemini 3.5 Flash-Lite...")
    decisions = batch_triage_with_gemini(new_papers)

    file_exists = os.path.exists(CANDIDATES_PATH)
    kept_count = 0

    with open(CANDIDATES_PATH, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CANDIDATE_HEADERS)
        if not file_exists:
            writer.writeheader()

        for d in decisions:
            if d.index < 0 or d.index >= len(new_papers):
                continue
            p = new_papers[d.index]
            processed_ids.add(p["unique_key"])

            status = "KEEP  " if d.keep else "REJECT"
            print(f"[{status}] ({d.waste_type}) {p['citation']} | {p['title'][:65]}...")

            if d.keep:
                kept_count += 1
                writer.writerow({
                    "openalex_id": p["openalex_id"],
                    "citation": p["citation"],
                    "doi": p["doi"],
                    "year": p["year"],
                    "waste_type": d.waste_type,
                    "title": p["title"],
                    "pdf_url": p["pdf_url"],
                    "reason": d.reason,
                })

    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(processed_ids), f, indent=2)

    print(f"\nDONE: Kept {kept_count}/{len(new_papers)} primary leaching papers. Total seen: {len(processed_ids)}.")


if __name__ == "__main__":
    main()
