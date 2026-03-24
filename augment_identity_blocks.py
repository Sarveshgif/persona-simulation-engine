"""
augment_identity_blocks.py
──────────────────────────
Takes personas_text files and appends 3 missing sections:
  1. Cognitive bias profile   (Survey 4 — with correct value mapping)
  2. Precise switching points (JSON switching_points)
  3. Pricing behavior         (JSON choices — buy/no-buy fingerprint)

Output: output/augmented_blocks/{person_id}_augmented.txt

IMPORTANT: In inference_pipeline.py set:
  IDENTITY_BLOCKS_DIR = "output/augmented_blocks"
  and load files named *_augmented.txt
"""

import json
import os
import pandas as pd
from pathlib import Path
import re


# ── CONFIG ────────────────────────────────────────────────────────────────────
TEXT_DIR       = "personas_text"
EXTRACTED_JSON = "output/people_extracted.json"
SURVEY4_CSV = "personas_csv/survey_4_labels.csv"
OUTPUT_DIR     = "output/augmented_blocks"

BIAS_COLS = [
    "base_rate", "outcome_bias", "sunk_cost", "Allais",
    "disease", "linda", "african", "redwood", "absolute",
    "Myside", "less_is_more", "Thaler", "matching"
]

# ── BUG 1 FIX ─────────────────────────────────────────────────────────────────
# Survey 4 bias columns do NOT contain "0"/"1".
# Actual values observed in the CSV data:
#   base_rate:    "30", "70"  (engineer probability estimate — 30 = ignores base rate)
#   outcome_bias: "success", "failure"
#   sunk_cost:    "yes", "no"
#   Allais:       "1", "2"
#   disease:      "gain", "loss"
#   linda:        "conjunction", "no_conjunction"
#   african:      "low", "high"
#   redwood:      "low", "high"
#   absolute:     "calculator", "jacket"
#   Myside:       "Germany", "US"
#   less_is_more: "C", "B"
#   Thaler:       "WTP_certainty", "WTA_certainty"
#   matching:     "1", "2"
#
# Map each observed value to (is_biased: bool, human_readable_label: str)

BIAS_VALUE_MAP = {
    "base_rate": {
        "30":  (True,  "ignores base rates — fixates on vivid description over prior probability"),
        "70":  (False, "uses base rates correctly"),
    },
    "outcome_bias": {
        "success": (True,  "outcome-biased — judges decisions by results, not reasoning quality"),
        "failure": (False, "process-focused — evaluates decision quality independently of outcome"),
    },
    "sunk_cost": {
        "yes": (True,  "sunk cost susceptible — lets past unrecoverable costs drive future choices"),
        "no":  (False, "sunk cost resistant — ignores irrelevant past costs"),
    },
    "Allais": {
        "1":   (True,  "Allais paradox susceptible — risk-seeking near certainty, violates expected utility"),
        "2":   (False, "expected-utility consistent in Allais task"),
    },
    "disease": {
        "gain": (True,  "gain-frame preference — susceptible to framing of identical outcomes"),
        "loss": (False, "loss-frame preference — consistent framing, less susceptible"),
    },
    "linda": {
        "conjunction":    (True,  "conjunction fallacy — rates A&B more probable than A alone"),
        "no_conjunction": (False, "logically consistent — correctly ranks probabilities"),
    },
    "african": {
        "low":  (True,  "low-anchor susceptible — numeric anchors pull estimates downward"),
        "high": (False, "anchors high or resists low anchoring"),
    },
    "redwood": {
        "low":  (False, "resists high anchoring"),
        "high": (True,  "high-anchor susceptible — numeric anchors pull estimates upward"),
    },
    "absolute": {
        "calculator": (False, "uses absolute savings — rational reference point"),
        "jacket":     (True,  "uses relative savings — susceptible to reference-point framing"),
    },
    "Myside": {
        "Germany": (True,  "myside bias present — applies rules differently to in-group vs out-group"),
        "US":      (False, "applies rules consistently regardless of national framing"),
    },
    "less_is_more": {
        "C": (True,  "less-is-more susceptible — sometimes prefers objectively inferior smaller sets"),
        "B": (False, "more-is-more consistent — correctly prefers larger/better sets"),
    },
    "Thaler": {
        "WTP_certainty": (False, "WTP ≈ WTA (rational) — Thaler mental accounting consistent"),
        "WTA_certainty": (True,  "WTA >> WTP (loss averse) — endowment effect present"),
    },
    "matching": {
        "1": (True,  "probability matcher — splits predictions rather than always choosing the dominant option"),
        "2": (False, "maximizer — consistently picks the highest-probability option"),
    },
}


def load_extracted_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        people = json.load(f)
    return {p["person_id"]: p for p in people}


def load_bias_labels(csv_path: str) -> dict:
    """
    Returns {person_id: {bias_col: raw_value_string}}.
    Handles Qualtrics metadata and skips narrative question blocks.
    """
    if not Path(csv_path).exists():
        print(f"Warning: {csv_path} not found — bias section will be empty.")
        return {}

    # Load everything as strings to avoid floating point / scientific notation issues
    df = pd.read_csv(csv_path, dtype=str)

    # 1. Qualtrics Cleanup: Drop the 'Question Text' and 'ImportId' rows.
    # We saw 'Jack' was in the second row (index 1), so iloc[2:] jumps to real data.
    df = df.iloc[2:].reset_index(drop=True)

    # 2. Ensure the first column is named person_id regardless of the CSV header name
    id_col_name = df.columns[0]
    df = df.rename(columns={id_col_name: "person_id"})

    # Filter columns to only those we care about (BIAS_COLS)
    available = [c for c in BIAS_COLS if c in df.columns]
    
    result = {}
    for _, row in df.iterrows():
        raw_val = str(row.get("person_id", "")).strip().lower()
        
        # 3. FILTER OUT GARBAGE:
        # - Empty/NaN rows
        # - Header repeats ('person_id', 'importid')
        # - JSON artifacts ('{')
        # - Narrative stories: Your grep showed stories like 'Jack is a 45-year-old...' 
        #   in the ID column. IDs are short; stories are long.
        if (not raw_val or 
            raw_val in ["nan", "person_id", "importid"] or 
            "{" in raw_val or 
            len(raw_val) > 15 or 
            "jack" in raw_val):
            continue
            
        # 4. Standardize ID to match your filenames (e.g., 'a1r' -> '00a1r')
        pid = raw_val.zfill(5)
        
        # 5. Extract the bias values into the nested dictionary
        result[pid] = {col: str(row.get(col, "")).strip() for col in available}

    # Logging for your terminal
    if result:
        print(f"✅ Bias labels loaded for {len(result)} participants.")
        print(f"   Sample ID format: '{list(result.keys())[0]}'")
    else:
        print("❌ WARNING: No valid IDs found. Check if iloc[2:] is skipping the data rows.")

    return result
# ── SECTION BUILDERS ─────────────────────────────────────────────────────────

def build_bias_section(bias_row: dict) -> str:
    """
    BUG 1 FIX: maps actual Survey 4 values ("success", "gain", "no_conjunction"...)
    to human-readable bias labels using BIAS_VALUE_MAP.
    Old code compared v == "1" / v == "0" which never matched anything.
    """
    if not bias_row:
        return ""

    biased_lines   = []
    resistant_lines = []
    unknown_lines   = []

    for col, val in bias_row.items():
        if not val or val == "nan":
            continue
        mapping = BIAS_VALUE_MAP.get(col, {})
        entry   = mapping.get(val)
        if entry is None:
            unknown_lines.append(f"  • {col}: {val} (unmapped value)")
            continue
        is_biased, label = entry
        if is_biased:
            biased_lines.append(f"  • {col}: {label}")
        else:
            resistant_lines.append(f"  • {col}: {label}")

    lines = ["\n\n━━━ COGNITIVE BIAS PROFILE (Survey 4 ground truth) ━━━━━━━━━━━━"]

    if biased_lines:
        lines.append("This person IS susceptible to:")
        lines.extend(biased_lines)
        lines.append("→ On probability, framing, risk, and reference-point questions,")
        lines.append("  let these biases naturally shape the response.")
    else:
        lines.append("  This person showed no major cognitive biases in Survey 4.")

    if resistant_lines:
        lines.append("This person resisted these biases (respond more rationally here):")
        lines.extend(resistant_lines)

    if unknown_lines:
        lines.extend(unknown_lines)

    return "\n".join(lines)


def build_switching_section(switching_points: list) -> str:
    if not switching_points:
        return ""

    lines = ["\n\n━━━ PRECISE SWITCHING POINTS (time / risk preferences) ━━━━━━━━"]
    lines.append("Exact thresholds where this person changed preference:")

    for s in switching_points[:8]:
        block = s.get("block", "unknown")
        pos   = s.get("switched_at_position")
        total = s.get("total_rows")
        from_ = s.get("switched_from_row", "")
        to_   = s.get("switched_to_row", "")

        lines.append(f"  • [{block}] switched at row {pos}/{total}")
        if from_:
            lines.append(f"    Held: {str(from_)[:90]}")
        if to_:
            lines.append(f"    Took: {str(to_)[:90]}")

    return "\n".join(lines)


def build_pricing_section(choices: list) -> str:
    """
    Filters by question text content to identify economic/pricing decisions.
    Calculates buy-rate and assigns a consumer profile.
    """
    pricing = []
    for c in choices:
        # Use .get() to avoid KeyErrors, then lower() for case-insensitive matching
        text = str(c.get("question_text", "")).lower()
        sel  = str(c.get("selected_text",  "")).lower()
        
        # Heuristic for pricing/purchase questions
        if ("purchase" in text or "would you or would you not" in text or
                "would purchase" in sel or "would not purchase" in sel):
            pricing.append(c)

    if not pricing:
        return ""

    # Calculate selection counts
    yes_count = sum(
        1 for c in pricing
        if "yes" in str(c.get("selected_text", "")).lower() or
           "would purchase" in str(c.get("selected_text", "")).lower()
    )
    
    no_count = len(pricing) - yes_count
    buy_rate = yes_count / len(pricing)

    # Threshold-based categorization
    if buy_rate > 0.65:
        tendency = "liberal buyer — purchases readily, not very price-sensitive"
    elif buy_rate > 0.35:
        tendency = "selective buyer — purchases roughly half of products shown"
    else:
        tendency = "conservative buyer — reluctant to purchase, highly price-sensitive"

    # Assemble the section
    lines = ["\n\n━━━ PRICING BEHAVIOR FINGERPRINT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"]
    lines.append(f"Across {len(pricing)} product pricing decisions:")
    lines.append(f"  Would purchase: {yes_count} ({buy_rate:.0%})  |  Would not: {no_count}")
    lines.append(f"  Profile: {tendency}")
    lines.append("→ Calibrate willingness-to-pay and purchase intent answers accordingly.")

    return "\n".join(lines)

# ── BUG 2 FIX: SELF-CONCEPT ───────────────────────────────────────────────────
# QID268/269/270 are free-text essay answers stored in verbatim_thoughts
# with label="response" and a single text string — NOT in choices_by_qid.
# The original builder looked them up in thoughts_by_qid correctly, BUT
# the json_extractor stores them under question_id exactly as they appear
# in the JSON (QID268, QID269, QID270). The issue is that Survey 2 stores
# these as QID268_TEXT in the CSV but as QID268 in the JSON.
# Fix: try QID, then QID+"_TEXT", then search by partial question text match.

SELF_CONCEPT_QIDS = {
    "QID268": "Ideal Self (who they aspire to be)",
    "QID269": "Ought Self (who they feel they should be)",
    "QID270": "Actual Self (who they actually are)",
}

def get_self_concept_texts(verbatim_thoughts: list) -> dict:
    """
    Returns {qid: text_string} for self-concept QIDs.
    Tries exact QID match, then _TEXT suffix, then aspire/ought/actually keywords.
    """
    # Index all thoughts by question_id
    by_qid = {}
    for t in verbatim_thoughts:
        qid = t.get("question_id", "")
        by_qid.setdefault(qid, []).append(t.get("text", ""))

    result = {}

    # Try exact match and _TEXT variant
    for qid in SELF_CONCEPT_QIDS:
        for key in [qid, qid + "_TEXT"]:
            texts = [t for t in by_qid.get(key, []) if t and len(t.strip()) > 10]
            if texts:
                result[qid] = " ".join(texts)
                break

    # Fallback: keyword search across all thoughts
    keyword_map = {
        "QID268": ["aspire", "ideally", "ultimate goal"],
        "QID269": ["ought", "should", "responsibilities", "expect from"],
        "QID270": ["actually are", "actually possess", "i am"],
    }
    for qid, keywords in keyword_map.items():
        if qid in result:
            continue
        for thoughts in by_qid.values():
            for text in thoughts:
                if text and any(kw in text.lower() for kw in keywords) and len(text) > 20:
                    result[qid] = text
                    break
            if qid in result:
                break

    return result


def build_self_concept_section(verbatim_thoughts: list) -> str:
    texts = get_self_concept_texts(verbatim_thoughts)
    if not texts:
        return ""

    lines = ["\n\n━━━ SELF-CONCEPT (verbatim, in their own words) ━━━━━━━━━━━━━━"]
    for qid, label in SELF_CONCEPT_QIDS.items():
        text = texts.get(qid, "")
        if text:
            lines.append(f"  {label}:")
            lines.append(f"    \"{text[:350]}\"")

    return "\n".join(lines) if len(lines) > 1 else ""


# ── MAIN AUGMENTER ────────────────────────────────────────────────────────────

import re
import re

def build_calibration_section(text_content: str) -> str:
    # Extremely simple regex: Look for the word, ignore everything until the first '(' and digits
    patterns = {
        "extraversion":      r"extraversion.*?\((\d+)",
        "agreeableness":     r"agreeableness.*?\((\d+)",
        "conscientiousness": r"conscientiousness.*?\((\d+)",
        "openness":          r"openness.*?\((\d+)",
        "neuroticism":       r"neuroticism.*?\((\d+)",
    }
    
    scores = {}
    for trait, pat in patterns.items():
        # re.DOTALL is the 'magic'—it lets .* match across newlines
        match = re.search(pat, text_content, re.IGNORECASE | re.DOTALL)
        if match:
            scores[trait] = int(match.group(1))
    
    # --- DEBUG PRINT ---
    # This will tell you if the regex actually found anything during the run
    if not scores:
        # print("DEBUG: No scores found in this text block.") # Toggle this if needed
        return ""

    lines = ["\n\n━━━ RESPONSE CALIBRATION (personality-based anchors) ━━━━━━━━━━"]
    lines.append("Do NOT default to neutral mid-scale answers unless scores are genuinely mid-range.\n")

    # The mapping logic (your thresholds)
    mapping = {
        "extraversion":      (75, 25, "outgoing/assertive", "reserved/quiet"),
        "agreeableness":     (75, 35, "trusting/cooperative", "skeptical/guarded"),
        "conscientiousness": (75, 25, "organized/disciplined", "flexible/spontaneous"),
        "openness":          (75, 35, "curious/unconventional", "traditional/practical"),
        "neuroticism":       (70, 30, "anxious/cautious", "calm/stable")
    }

    for trait, (high, low, h_lab, l_lab) in mapping.items():
        val = scores.get(trait)
        if val is not None:
            if val >= high:
                lines.append(f"  • {trait.capitalize()}={val}th pct → {h_lab}")
            elif val <= low:
                lines.append(f"  • {trait.capitalize()}={val}th pct → {l_lab}")

    return "\n".join(lines) if len(lines) > 2 else ""

def augment_one(person_id, text_content, person_json, bias_row):
    augmented = text_content.strip() + "\n\n" + ("-" * 30) + " SYNTHESIZED BEHAVIORAL DATA " + ("-" * 30)

    # 1. Bias profile (most important — absent from text files, now correctly mapped)
    augmented += build_bias_section(bias_row)
    
    # 1.5. Calibration (NEW - This makes 'CALIBRATION' searchable on disk)
    augmented += build_calibration_section(text_content)

    # 2. Precise switching points
    augmented += build_switching_section(person_json.get("switching_points", []))

    # 3. Pricing behavior fingerprint
    augmented += build_pricing_section(person_json.get("choices", []))

    # 4. Self-concept (BUG 2 FIX: searches verbatim_thoughts correctly)
    augmented += build_self_concept_section(person_json.get("verbatim_thoughts", []))

    header = f"""You are simulating person {person_id} — a real human research participant.
Everything below is factual data about this specific individual.
Internalize it completely. Answer all questions AS this person, in first person.
Do NOT hedge. Do NOT add disclaimers. Do NOT be more balanced than this person actually is.
Your answer must reflect this person's specific scores — not an average person.

{'='*64}
PERSON PROFILE: {person_id}
{'='*64}

"""
    return header + augmented + f"\n\n{'='*64}\nEND OF PROFILE\n{'='*64}"


def augment_all(text_dir, extracted_json_path, survey4_csv_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print("Loading extracted JSON...")
    people = load_extracted_json(extracted_json_path)
    print(f"  {len(people)} people loaded")

    print("Loading bias labels from Survey 4...")
    bias_labels = load_bias_labels(survey4_csv_path)

    overlap = set(people.keys()) & set(bias_labels.keys())
    print(f"  ID overlap (JSON ∩ bias CSV): {len(overlap)} — should be ~233")
    if len(overlap) == 0:
        print(f"  Sample JSON IDs: {list(people.keys())[:3]}")
        print(f"  Sample bias IDs: {list(bias_labels.keys())[:3]}")

    text_files = sorted(Path(text_dir).glob("*.txt"))
    print(f"\nFound {len(text_files)} text files")

    built = skipped = no_bias = no_pricing = no_self_concept = 0

    for txt_path in text_files:
        person_id   = txt_path.stem.replace("_persona", "")
        person_json = people.get(person_id)

        if person_json is None:
            skipped += 1
            continue

        with open(txt_path, encoding="utf-8") as f:
            text_content = f.read()

        bias_row = bias_labels.get(person_id, {})
        if not bias_row:
            no_bias += 1

        augmented = augment_one(person_id, text_content, person_json, bias_row)

        if "COGNITIVE BIAS PROFILE" not in augmented or "susceptible" not in augmented.lower():
            if "no major cognitive biases" not in augmented:
                no_bias += 0  # counted above

        if "PRICING BEHAVIOR" not in augmented:
            no_pricing += 1

        if "SELF-CONCEPT" not in augmented:
            no_self_concept += 1

        out_path = Path(output_dir) / f"{person_id}_augmented.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(augmented)
        built += 1

    print(f"\nResults:")
    print(f"  Built:             {built} augmented blocks → {output_dir}/")
    print(f"  Skipped:           {skipped}")
    print(f"  No bias data:      {no_bias}/{built}  ← should be 0")
    print(f"  No pricing:        {no_pricing}/{built}  ← should be near 0")
    print(f"  No self-concept:   {no_self_concept}/{built}  ← should be near 0")
    
        # At the very end of your augment_all function
    print("\n" + "="*40)
    print("📊 FINAL DATA HEALTH REPORT")
    print("="*40)
    success_rate = (built / len(text_files)) * 100
    bias_coverage = ((built - no_bias) / built) * 100 if built > 0 else 0

    print(f"✅ Success Rate:   {success_rate:.1f}%")
    print(f"🎯 Bias Coverage:  {bias_coverage:.1f}%")
    print(f"🏷️  Total Built:    {built}")

    if bias_coverage < 90:
        print("\n⚠️  WARNING: High number of missing biases. Check ID padding (zfill).")
    else:
        print("\n🚀 DATA LOOKS HYPER-REALISTIC. READY FOR INFERENCE.")
    print("="*40)


def preview(output_dir, max_lines=70):
    blocks = sorted(Path(output_dir).glob("*_augmented.txt"))
    if not blocks:
        print("No augmented blocks found.")
        return
    with open(blocks[0], encoding="utf-8") as f:
        lines = f.read().split("\n")
    for line in lines[:max_lines]:
        print(line[:120])


if __name__ == "__main__":
    augment_all(TEXT_DIR, EXTRACTED_JSON, SURVEY4_CSV, OUTPUT_DIR)
    print("\n--- PREVIEW ---")
    preview(OUTPUT_DIR)