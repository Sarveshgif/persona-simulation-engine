import pandas as pd
import json
import os
from pathlib import Path

# ── CONFIG ───────────────────────────────────────────────────────────────────
CSV_DIR    = "personas_csv"
OUTPUT_DIR = "output"

# ── WHAT WE EXTRACT PER SURVEY ───────────────────────────────────────────────
# Survey 1: Big Five items, values ratings, political opinions
# Survey 2: Trust game receiver choices, individualism/collectivism
# Survey 3: Need for closure, spending habits, depression items, dictator thoughts
# Survey 4: 13 cognitive bias labels (the irreplaceable ones)

SURVEY1_COLS = {
    # Values (24 items rated 1-9)
    "values": [f"Agentic Communal _{i}" for i in range(1, 25)],
    # Political opinions (support/oppose 10 policies)
    "politics": [f"False Cons. self _{i}" for i in [1,2,3,4,5,6,7,8,9,10]],
    # Ultimatum game receiver (all 6 accept/reject decisions)
    "ultimatum_receiver": ["Q225", "Q226", "Q227", "Q228", "Ut", "Ultimatum - receive"],
}

SURVEY2_COLS = {
    # Trust game receiver choices (key for conditional generosity)
    "trust_receiver": [
        "Trust - receiver 5",
        "Trust - receiver 4",
        "Trust - receiver 3",
        "Trust - receiver 2",
        "Trust - receiver 1",
    ],
    # Trust game sender choice
    "trust_sender": ["Trust game - sender"],
    # Trust game thoughts
    "trust_thoughts_sender": [f"Trust Thought Send _{x}" for x in [1, 11, 2, 3, 4, 5]],
    "trust_thoughts_receiver": [f"Trust Though rec _{i}" for i in range(1, 7)],
    # Individualism/collectivism items
    "individualism": [f"Individualism_{i}" for i in range(1, 17)],
    # Conscientiousness (secondary measure)
    "conscientiousness2": [f"Conscientiousness_{i}" for i in range(1, 9)],
}

SURVEY3_COLS = {
    # Need for closure (15 items)
    "need_for_closure": [f"Need for closure _{i}" for i in range(1, 16)],
    # Spending habits (tightwad/spendthrift)
    "spending": ["Spendthrift", "Q32", "Q33", "Q34"],
    # Dictator game thoughts (verbatim)
    "dictator_thoughts": [f"Q275_{i}" for i in range(1, 7)],
    # Self-monitoring items
    "self_monitoring": [f"Self-Monitoring_{i}" for i in range(1, 14)],
    # Need for uniqueness
    "need_for_uniqueness": [f"Need for uniqueness _{i}" for i in range(1, 13)],
    # Maximization scale
    "maximization": [f"Maximization_{i}" for i in range(1, 7)],
    # Regulatory focus
    "regulatory_focus": [f"Regulatory Focus _{i}" for i in range(1, 11)],
    # Wason selection task
    "wason": [f"Wason Selection _{i}" for i in range(1, 5)],
    # Dictator game choice
    "dictator": ["Dictator"],
}

SURVEY4_COLS = [
    "base_rate", "outcome_bias", "sunk_cost", "Allais",
    "disease", "linda", "african", "redwood", "absolute",
    "Myside", "less_is_more", "Thaler", "matching"
]
# ─────────────────────────────────────────────────────────────────────────────


def load_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV with Qualtrics triple-header format.
    Row 0 = column names (used as header)
    Row 1 = full question text  → drop
    Row 2 = ImportId metadata   → drop
    Row 3+ = actual data
    """
    df = pd.read_csv(path, header=0, dtype=str)
    # Drop the two metadata rows (question text + ImportId)
    df = df.iloc[2:].reset_index(drop=True)
    df.columns = df.columns.str.strip()
    return df


def safe_cols(df: pd.DataFrame, cols: list) -> list:
    """Return only columns that actually exist in the dataframe."""
    return [c for c in cols if c in df.columns]


def extract_survey1(path: str) -> pd.DataFrame:
    df = load_csv(path)
    id_col = df.columns[0]

    keep = [id_col]
    for group_cols in SURVEY1_COLS.values():
        keep += safe_cols(df, group_cols)

    result = df[list(dict.fromkeys(keep))].copy()
    result = result.rename(columns={id_col: "person_id"})
    print(f"  Survey 1: {len(result)} rows, {len(result.columns)-1} feature cols")
    return result


def extract_survey2(path: str) -> pd.DataFrame:
    df = load_csv(path)
    id_col = df.columns[0]

    keep = [id_col]
    for group_cols in SURVEY2_COLS.values():
        keep += safe_cols(df, group_cols)

    result = df[list(dict.fromkeys(keep))].copy()
    result = result.rename(columns={id_col: "person_id"})
    print(f"  Survey 2: {len(result)} rows, {len(result.columns)-1} feature cols")
    return result


def extract_survey3(path: str) -> pd.DataFrame:
    df = load_csv(path)
    id_col = df.columns[0]

    keep = [id_col]
    for group_cols in SURVEY3_COLS.values():
        keep += safe_cols(df, group_cols)

    result = df[list(dict.fromkeys(keep))].copy()
    result = result.rename(columns={id_col: "person_id"})
    print(f"  Survey 3: {len(result)} rows, {len(result.columns)-1} feature cols")
    return result


def extract_survey4(path: str) -> pd.DataFrame:
    df = load_csv(path)
    id_col = df.columns[0]

    available = safe_cols(df, SURVEY4_COLS)
    missing   = [c for c in SURVEY4_COLS if c not in df.columns]
    if missing:
        print(f"  Warning: missing bias cols: {missing}")

    result = df[[id_col] + available].copy()
    result = result.rename(columns={id_col: "person_id"})
    print(f"  Survey 4: {len(result)} rows, {len(available)} bias label cols")
    return result


def find_csv(survey_dir: str, keywords: list) -> str:
    """Find a CSV file by matching keywords in its filename."""
    for path in Path(survey_dir).glob("*.csv"):
        name = path.name.lower()
        if all(k.lower() in name for k in keywords):
            return str(path)
    return None


def find_all_csvs(survey_dir: str):
    """
    Auto-detect which CSV is which survey based on filename patterns.
    Returns (s1_path, s2_path, s3_path, s4_path).
    """
    csvs = sorted(Path(survey_dir).glob("*.csv"))
    print(f"Found {len(csvs)} CSV files:")
    for c in csvs:
        print(f"  {c.name}")

    # Try to match by common naming patterns
    s1 = s2 = s3 = s4 = None
    for c in csvs:
        n = c.name.lower()
        if "survey4" in n or "survey_4" in n or "s4" in n or "4" in n and "bias" in n:
            s4 = str(c)
        elif "survey3" in n or "survey_3" in n or "s3" in n:
            s3 = str(c)
        elif "survey2" in n or "survey_2" in n or "s2" in n:
            s2 = str(c)
        elif "survey1" in n or "survey_1" in n or "s1" in n:
            s1 = str(c)

    # Fallback: assign by order if naming didn't match
    if not all([s1, s2, s3, s4]) and len(csvs) == 4:
        print("  Could not auto-detect by name — assigning by sort order (1,2,3,4)")
        s1, s2, s3, s4 = [str(c) for c in csvs]

    return s1, s2, s3, s4


def merge_all(s1: pd.DataFrame, s2: pd.DataFrame,
              s3: pd.DataFrame, s4: pd.DataFrame) -> pd.DataFrame:
    """Merge all four survey extracts on person_id."""
    merged = s1.merge(s2, on="person_id", how="outer", suffixes=("", "_s2"))
    merged = merged.merge(s3, on="person_id", how="outer", suffixes=("", "_s3"))
    merged = merged.merge(s4, on="person_id", how="outer", suffixes=("", "_s4"))
    print(f"\nMerged: {len(merged)} people × {len(merged.columns)} columns")
    return merged


def preview(df: pd.DataFrame, n: int = 3):
    print("\n--- PREVIEW (first 3 rows, key columns) ---")
    key_cols = ["person_id"] + [c for c in SURVEY4_COLS if c in df.columns][:5]
    print(df[key_cols].head(n).to_string(index=False))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\nScanning '{CSV_DIR}' for survey CSVs...")
    s1_path, s2_path, s3_path, s4_path = find_all_csvs(CSV_DIR)

    print("\nExtracting surveys...")
    results = {}

    if s1_path:
        print(f"\nSurvey 1 → {Path(s1_path).name}")
        results["s1"] = extract_survey1(s1_path)
        results["s1"].to_csv(f"{OUTPUT_DIR}/csv_survey1_extracted.csv", index=False)
        print(f"  Saved → {OUTPUT_DIR}/csv_survey1_extracted.csv")
    else:
        print("Survey 1 not found — skipping")

    if s2_path:
        print(f"\nSurvey 2 → {Path(s2_path).name}")
        results["s2"] = extract_survey2(s2_path)
        results["s2"].to_csv(f"{OUTPUT_DIR}/csv_survey2_extracted.csv", index=False)
        print(f"  Saved → {OUTPUT_DIR}/csv_survey2_extracted.csv")
    else:
        print("Survey 2 not found — skipping")

    if s3_path:
        print(f"\nSurvey 3 → {Path(s3_path).name}")
        results["s3"] = extract_survey3(s3_path)
        results["s3"].to_csv(f"{OUTPUT_DIR}/csv_survey3_extracted.csv", index=False)
        print(f"  Saved → {OUTPUT_DIR}/csv_survey3_extracted.csv")
    else:
        print("Survey 3 not found — skipping")

    if s4_path:
        print(f"\nSurvey 4 → {Path(s4_path).name}")
        results["s4"] = extract_survey4(s4_path)
        results["s4"].to_csv(f"{OUTPUT_DIR}/csv_survey4_extracted.csv", index=False)
        print(f"  Saved → {OUTPUT_DIR}/csv_survey4_extracted.csv")
    else:
        print("Survey 4 not found — skipping")

    # Merge everything into one master CSV
    if len(results) == 4:
        merged = merge_all(results["s1"], results["s2"], results["s3"], results["s4"])
        merged_path = f"{OUTPUT_DIR}/csv_all_surveys_merged.csv"
        merged.to_csv(merged_path, index=False)
        print(f"\nSaved master merge → {merged_path}")
        preview(merged)
    else:
        print(f"\nOnly {len(results)}/4 surveys found — skipping merge")
        print("Check that your CSV filenames contain 'survey1', 'survey2', etc.")
        print(f"Files in {CSV_DIR}:")
        for f in Path(CSV_DIR).glob("*.csv"):
            print(f"  {f.name}")

    print("\nDone. Check your output/ folder.")


if __name__ == "__main__":
    main()
    