import json
import os
import pandas as pd
from pathlib import Path

# ── CONFIG ───────────────────────────────────────────────────────────────────
TEXT_DIR       = "personas_text"
EXTRACTED_JSON = "output/people_extracted.json"
SURVEY4_CSV    = "personas_csv/survey4.csv"
OUTPUT_DIR     = "output/identity_blocks"

BIAS_COLS = [
    "base_rate", "outcome_bias", "sunk_cost", "Allais",
    "disease", "linda", "african", "redwood", "absolute",
    "Myside", "less_is_more", "Thaler", "matching"
]

GAME_QIDS = {
    "QID231": "dictator_sender",
    "QID117": "trust_sender",
    "QID118": "trust_receiver_sent5",
    "QID119": "trust_receiver_sent4",
    "QID120": "trust_receiver_sent3",
    "QID121": "trust_receiver_sent2",
    "QID122": "trust_receiver_sent1",
    "QID224": "ultimatum_sender",
    "QID84":  "discount_rate",
    "QID246": "present_bias",
    "QID250": "risk_aversion",
}

SELF_CONCEPT_QIDS = {
    "QID268": "Ideal Self",
    "QID269": "Ought Self",
    "QID270": "Actual Self",
}

# ─────────────────────────────────────────────────────────────────────────────


def load_extracted(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        people = json.load(f)
    return {p["person_id"]: p for p in people}


# ── BUG 1 FIX ─────────────────────────────────────────────────────────────────
# The Survey 4 CSV has THREE header rows:
#   Row 0: short column names  ← pandas uses this as header
#   Row 1: full question text  ← must drop
#   Row 2: ImportId metadata   ← must drop
#   Row 3+: actual data
#
# The old code only dropped row 1, leaving row 2 (ImportId strings like
# '{"ImportId":"base_rate"}') as the first data row. When iterating, no
# person_id matched anything, so bias_row was always {}.
#
# Fix: drop BOTH rows 0 and 1 (after pandas reads row 0 as header).

def load_bias_labels(csv_path: str) -> dict:
    if not Path(csv_path).exists():
        print(f"Warning: {csv_path} not found. Bias labels will be empty.")
        return {}

    df = pd.read_csv(csv_path, header=0, dtype=str)

    # Drop the TWO metadata rows (full question text + ImportId row)
    df = df.iloc[2:].reset_index(drop=True)

    id_col = df.columns[0]
    df = df.rename(columns={id_col: "person_id"})

    available_bias = [c for c in BIAS_COLS if c in df.columns]
    missing        = [c for c in BIAS_COLS if c not in df.columns]
    if missing:
        print(f"  Note: bias columns not found in CSV: {missing}")

    # Verify we got real data not ImportId strings
    if len(df) > 0:
        sample_id = str(df["person_id"].iloc[0])
        if "ImportId" in sample_id or "{" in sample_id:
            print("  WARNING: bias CSV still has metadata in row 0 — check header structure")
        else:
            print(f"  Bias labels loaded: {len(df)} people, {len(available_bias)} bias cols")

    result = {}
    for _, row in df.iterrows():
        pid = str(row["person_id"]).strip()
        if pid and pid != "nan":
            result[pid] = {col: str(row[col]).strip() for col in available_bias}
    return result


def get_choices_by_qid(person: dict) -> dict:
    return {c["question_id"]: c for c in person.get("choices", [])}


def get_thoughts_by_qid(person: dict) -> dict:
    out = {}
    for t in person.get("verbatim_thoughts", []):
        qid = t["question_id"]
        out.setdefault(qid, []).append(t["text"])
    return out


def get_switching_by_qid(person: dict) -> dict:
    return {s["question_id"]: s for s in person.get("switching_points", [])}


# ── BUG 2 FIX ─────────────────────────────────────────────────────────────────
# Self-concept answers (QID268/269/270) are stored as plain Text strings
# in verbatim_thoughts, NOT as thought lists. The extractor stores them
# with label="response" and a single text value.
#
# The old code called thoughts_by_qid.get(qid, []) which returned a list
# of the raw text strings — but then did " ".join(thoughts) which worked
# IF the QID appeared at all. The real problem was that these QIDs stored
# their content as a single string entry, and the lookup returned [] when
# the qid key wasn't present.
#
# Root cause: json_extractor.py stores free-text as:
#   {"question_id": "QID268", "label": "response", "text": "I aspire to..."}
# So thoughts_by_qid["QID268"] = ["I aspire to..."]  — this SHOULD work.
#
# The actual bug: self-concept QIDs in Survey 2 use QID268_TEXT not QID268.
# The JSON extractor may store them under the wrong key.
# Fix: try both the base QID and the _TEXT suffix variant.

def get_self_concept(thoughts_by_qid: dict, qid: str) -> str:
    """
    Retrieve self-concept text, trying both 'QID268' and 'QID268_TEXT' variants.
    Returns empty string if not found.
    """
    # Try exact QID first
    texts = thoughts_by_qid.get(qid, [])
    if texts:
        return " ".join(t for t in texts if t and len(t.strip()) > 5)

    # Try _TEXT suffix variant (Qualtrics sometimes appends this)
    texts = thoughts_by_qid.get(qid + "_TEXT", [])
    if texts:
        return " ".join(t for t in texts if t and len(t.strip()) > 5)

    return ""


def format_bias_section(bias_row: dict) -> str:
    if not bias_row:
        return "  Bias data not available — Survey 4 CSV not loaded correctly."

    fell_for = [k for k, v in bias_row.items() if v == "1"]
    resisted = [k for k, v in bias_row.items() if v == "0"]
    unknown  = [k for k, v in bias_row.items() if v not in ("0", "1")]

    lines = []
    if fell_for:
        lines.append(f"  Susceptible to: {', '.join(fell_for)}")
        lines.append("  → On questions involving probability, framing, or reference points,")
        lines.append("    let these biases shape the response.")
    else:
        lines.append("  Susceptible to: none detected")

    if resisted:
        lines.append(f"  Resistant to:   {', '.join(resisted)}")

    if unknown:
        lines.append(f"  Unknown/missing: {', '.join(unknown)}")

    return "\n".join(lines)


def format_switching_section(switching_by_qid: dict) -> str:
    lines = []

    s = switching_by_qid.get("QID84")
    if s:
        lines.append(f"  Discount patience: switched at row {s['switched_at_position']}/{s['total_rows']}")
        lines.append(f"    Waited until: {s['switched_to_row']}")

    s = switching_by_qid.get("QID246")
    if s:
        lines.append(f"  Present bias:      switched at row {s['switched_at_position']}/{s['total_rows']}")
        lines.append(f"    Preferred now when: {s['switched_to_row']}")

    s = switching_by_qid.get("QID250")
    if s:
        lines.append(f"  Risk aversion:     switched at row {s['switched_at_position']}/{s['total_rows']}")
        lines.append(f"    Took sure amount at: {s['switched_to_row']}")

    return "\n".join(lines) if lines else "  No switching point data found."


def format_trust_game_section(choices_by_qid: dict, thoughts_by_qid: dict) -> str:
    lines = []

    c = choices_by_qid.get("QID117")
    if c:
        lines.append(f"  As sender: {c['selected_text']}")

    receiver_map = {
        "QID118": "received $5 (→$15)",
        "QID119": "received $4 (→$12)",
        "QID120": "received $3 (→$9)",
        "QID121": "received $2 (→$6)",
        "QID122": "received $1 (→$3)",
    }
    receiver_lines = []
    for qid, label in receiver_map.items():
        c = choices_by_qid.get(qid)
        if c:
            receiver_lines.append(f"    {label}: {c['selected_text']}")
    if receiver_lines:
        lines.append("  As receiver (return function):")
        lines.extend(receiver_lines)

    for qid, label in [("QID271", "Sender thoughts"), ("QID272", "Receiver thoughts")]:
        thoughts = thoughts_by_qid.get(qid, [])
        if thoughts:
            lines.append(f"  {label}: {' | '.join(thoughts[:4])}")

    return "\n".join(lines) if lines else "  Trust game data not found."


def format_dictator_section(choices_by_qid: dict, thoughts_by_qid: dict) -> str:
    lines = []
    c = choices_by_qid.get("QID231")
    if c:
        opts   = c.get("options_shown") or []
        pos    = c.get("selected_pos")
        n_opts = len(opts) if opts else 6
        if isinstance(pos, int) and n_opts > 1:
            generosity_pct = round((1 - (pos - 1) / (n_opts - 1)) * 100)
        else:
            generosity_pct = "?"
        lines.append(f"  Chose: {c['selected_text']}  (generosity: ~{generosity_pct}% of max)")

    thoughts = thoughts_by_qid.get("QID275", [])
    if thoughts:
        lines.append(f"  Thoughts: {' | '.join(thoughts[:4])}")

    return "\n".join(lines) if lines else "  Dictator game data not found."


def build_identity_block(person_id: str,
                         text_content: str,
                         person_json: dict,
                         bias_row: dict) -> str:

    choices_by_qid   = get_choices_by_qid(person_json)
    thoughts_by_qid  = get_thoughts_by_qid(person_json)
    switching_by_qid = get_switching_by_qid(person_json)

    # ── BUG 2 FIX: use get_self_concept() which tries both QID and QID_TEXT ──
    self_concept_lines = []
    for qid, label in SELF_CONCEPT_QIDS.items():
        text = get_self_concept(thoughts_by_qid, qid)
        if text:
            self_concept_lines.append(f"  {label}: {text}")

    self_concept_section = (
        "\n".join(self_concept_lines)
        if self_concept_lines
        else "  Self-concept answers not found in extracted data."
    )

    block = f"""╔══════════════════════════════════════════════════════════════╗
  IDENTITY BLOCK: {person_id}
╚══════════════════════════════════════════════════════════════╝

━━━ FULL PROFILE (demographics, personality, scores) ━━━━━━━━━
{text_content.strip()}

━━━ COGNITIVE BIAS PROFILE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{format_bias_section(bias_row)}

━━━ DECISION SWITCHING POINTS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{format_switching_section(switching_by_qid)}

━━━ TRUST GAME (conditional generosity) ━━━━━━━━━━━━━━━━━━━━━
{format_trust_game_section(choices_by_qid, thoughts_by_qid)}

━━━ DICTATOR GAME (unconditional generosity) ━━━━━━━━━━━━━━━━
{format_dictator_section(choices_by_qid, thoughts_by_qid)}

━━━ SELF-CONCEPT (verbatim answers) ━━━━━━━━━━━━━━━━━━━━━━━━━
{self_concept_section}

━━━ END OF IDENTITY BLOCK ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""

    return block


def build_all(text_dir: str,
              extracted_json: str,
              survey4_csv: str,
              output_dir: str):

    os.makedirs(output_dir, exist_ok=True)

    print("Loading extracted JSON data...")
    people = load_extracted(extracted_json)
    print(f"  {len(people)} people loaded")

    print("Loading bias labels from Survey 4...")
    bias_labels = load_bias_labels(survey4_csv)
    print(f"  {len(bias_labels)} people with bias labels")

    # Diagnostic: check overlap
    json_ids = set(people.keys())
    bias_ids = set(bias_labels.keys())
    overlap  = json_ids & bias_ids
    print(f"  ID overlap (JSON ∩ bias CSV): {len(overlap)} people")
    if len(overlap) == 0:
        print("  WARNING: zero overlap — person IDs may not match between JSON and CSV")
        print(f"  Sample JSON IDs:  {list(json_ids)[:3]}")
        print(f"  Sample bias IDs:  {list(bias_ids)[:3]}")

    text_files = list(Path(text_dir).glob("*.txt"))
    print(f"\nFound {len(text_files)} text files in '{text_dir}'")

    built = skipped = bias_found = self_concept_found = 0

    for txt_path in text_files:
        person_id = txt_path.stem.replace("_persona", "")

        person_json = people.get(person_id)
        if person_json is None:
            skipped += 1
            continue

        with open(txt_path, encoding="utf-8") as f:
            text_content = f.read()

        bias_row = bias_labels.get(person_id, {})
        if bias_row:
            bias_found += 1

        block = build_identity_block(person_id, text_content, person_json, bias_row)

        # Track self-concept success
        if "Self-concept answers not found" not in block:
            self_concept_found += 1

        out_path = Path(output_dir) / f"{person_id}_block.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(block)

        built += 1

    print(f"\nResults:")
    print(f"  Built:                {built} identity blocks → {output_dir}/")
    print(f"  Skipped (no JSON):    {skipped}")
    print(f"  With bias labels:     {bias_found}/{built}  ← should be ~233")
    print(f"  With self-concept:    {self_concept_found}/{built}  ← should be ~233")

    if bias_found == 0:
        print("\n  ACTION NEEDED: Zero bias labels found.")
        print("  Check that survey4.csv person_id column matches JSON person_ids.")
    if self_concept_found == 0:
        print("\n  ACTION NEEDED: Zero self-concept answers found.")
        print("  QID268/QID269/QID270 may be stored under different keys in extracted JSON.")
        print("  Run: python3 debug_selfconcept.py  (see below)")


def preview_block(output_dir: str, index: int = 0):
    blocks = sorted(Path(output_dir).glob("*_block.txt"))
    if not blocks:
        print("No blocks found.")
        return
    with open(blocks[index], encoding="utf-8") as f:
        print(f.read())


def debug_self_concept(extracted_json: str, n: int = 3):
    """
    Print what's actually stored for QID268/269/270 in the first N people.
    Run this if self_concept_found == 0 to diagnose the key structure.
    """
    print("\n=== SELF-CONCEPT DEBUG ===")
    people = load_extracted(extracted_json)
    target_qids = {"QID268", "QID269", "QID270", "QID268_TEXT", "QID269_TEXT", "QID270_TEXT"}

    for pid, person in list(people.items())[:n]:
        print(f"\nPerson: {pid}")
        thoughts = person.get("verbatim_thoughts", [])
        found = [t for t in thoughts if t["question_id"] in target_qids]
        if found:
            for t in found:
                print(f"  QID={t['question_id']} label={t['label']}: {t['text'][:80]}")
        else:
            print(f"  No QID268/269/270 found. Sample QIDs in verbatim_thoughts:")
            sample_qids = list({t["question_id"] for t in thoughts})[:10]
            print(f"  {sample_qids}")


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "debug":
        debug_self_concept(EXTRACTED_JSON)
    else:
        build_all(TEXT_DIR, EXTRACTED_JSON, SURVEY4_CSV, OUTPUT_DIR)
        print("\n--- PREVIEW OF FIRST BLOCK ---")
        preview_block(OUTPUT_DIR)