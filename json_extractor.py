import json
import os
import pandas as pd
from pathlib import Path

# ── CONFIG ───────────────────────────────────────────────────────────────────
JSON_DIR   = "personas_json"
OUTPUT_DIR = "output"
# ─────────────────────────────────────────────────────────────────────────────

def get_person_id(path: Path) -> str:
    """12345_persona.json  →  12345"""
    return path.stem.replace("_persona", "")


def iter_questions(data: list):
    """
    Yield every question dict from the nested block/questions structure.
    data is a list of blocks; each block has a 'Questions' list.
    """
    for block in data:
        block_name = block.get("BlockName", "unknown")
        for q in block.get("Questions", []):
            q["_block"] = block_name
            yield q


def extract_switching_points(questions: list) -> list:
    """
    Find questions where the person switched from option 1 to option 2
    in an ordered list (discount rate, risk aversion, loss aversion tasks).
    """
    results = []
    for q in questions:
        answers  = q.get("Answers", {})
        selected = answers.get("SelectedByPosition")

        if not isinstance(selected, list):
            continue
        if not all(x in [1, 2] for x in selected):
            continue

        for i in range(1, len(selected)):
            if selected[i - 1] == 1 and selected[i] == 2:
                rows = q.get("Rows", [])
                results.append({
                    "question_id":          q.get("QuestionID"),
                    "block":                q.get("_block"),
                    "question_text":        q.get("QuestionText", "")[:120],
                    "switched_at_position": i,
                    "total_rows":           len(selected),
                    "pattern":              selected,
                    "switched_from_row":    rows[i - 1] if rows else None,
                    "switched_to_row":      rows[i]     if rows else None,
                })
                break
    return results


def extract_verbatim_thoughts(questions: list) -> list:
    """
    Pull free-text answers — trust/dictator game thoughts,
    self-concept answers, forward flow words, open-ended responses.
    """
    results = []
    for q in questions:
        answers = q.get("Answers", {})
        text    = answers.get("Text")

        if text is None:
            continue

        # Plain string (self-concept, CRT, numeric answers)
        if isinstance(text, str) and text.strip():
            results.append({
                "question_id":   q.get("QuestionID"),
                "block":         q.get("_block"),
                "question_text": q.get("QuestionText", "")[:120],
                "thought_index": 0,
                "label":         "response",
                "text":          text.strip(),
            })

        # List of {label: text} dicts (thought-listing tasks)
        elif isinstance(text, list):
            for idx, item in enumerate(text):
                if isinstance(item, dict):
                    for label, value in item.items():
                        if value and str(value).strip():
                            results.append({
                                "question_id":   q.get("QuestionID"),
                                "block":         q.get("_block"),
                                "question_text": q.get("QuestionText", "")[:120],
                                "thought_index": idx,
                                "label":         label,
                                "text":          str(value).strip(),
                            })
    return results


def extract_choices(questions: list) -> list:
    """
    For every MC/Matrix question, record what was chosen and the full option list.
    """
    results = []
    for q in questions:
        if q.get("QuestionType") not in ("MC", "Matrix"):
            continue

        answers = q.get("Answers", {})
        pos     = answers.get("SelectedByPosition")
        txt     = answers.get("SelectedText")
        opts    = q.get("Options") or q.get("Columns")

        if pos is None:
            continue

        results.append({
            "question_id":   q.get("QuestionID"),
            "block":         q.get("_block"),
            "question_text": q.get("QuestionText", "")[:120],
            "selected_pos":  pos,
            "selected_text": txt,
            "options_shown": opts,
        })
    return results


def extract_person(json_path: Path) -> dict:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    person_id = get_person_id(json_path)
    questions  = list(iter_questions(data))

    return {
        "person_id":         person_id,
        "n_questions":       len(questions),
        "switching_points":  extract_switching_points(questions),
        "verbatim_thoughts": extract_verbatim_thoughts(questions),
        "choices":           extract_choices(questions),
    }


def extract_all(json_dir: str) -> list:
    results, failed = [], []
    paths = list(Path(json_dir).glob("*.json"))
    print(f"Found {len(paths)} JSON files in '{json_dir}'")

    for path in paths:
        try:
            results.append(extract_person(path))
        except Exception as e:
            failed.append((path.name, str(e)))

    print(f"Successfully extracted: {len(results)}")
    if failed:
        print(f"Failed ({len(failed)}):")
        for name, err in failed:
            print(f"  {name}: {err}")
    return results


def save_outputs(people: list, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Full JSON dump
    full_path = os.path.join(output_dir, "people_extracted.json")
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(people, f, indent=2)
    print(f"\nSaved full extract       → {full_path}")

    # 2. Switching points CSV
    rows = []
    for p in people:
        for s in p["switching_points"]:
            rows.append({"person_id": p["person_id"], **s})
    if rows:
        path = os.path.join(output_dir, "switching_points.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Saved switching points   → {path}  ({len(rows)} rows)")
    else:
        print("No switching points found")

    # 3. Verbatim thoughts CSV
    rows = []
    for p in people:
        for t in p["verbatim_thoughts"]:
            rows.append({"person_id": p["person_id"], **t})
    if rows:
        path = os.path.join(output_dir, "verbatim_thoughts.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Saved verbatim thoughts  → {path}  ({len(rows)} rows)")
    else:
        print("No verbatim thoughts found")

    # 4. Choices CSV
    rows = []
    for p in people:
        for c in p["choices"]:
            rows.append({"person_id": p["person_id"], **c})
    if rows:
        path = os.path.join(output_dir, "choices.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Saved choices            → {path}  ({len(rows)} rows)")
    else:
        print("No choices found")


def preview_one(people: list, index: int = 0):
    if not people:
        print("No data to preview.")
        return
    p = people[index]
    print("\n" + "=" * 60)
    print(f"PREVIEW: {p['person_id']}  ({p['n_questions']} questions parsed)")
    print("=" * 60)

    print(f"\n--- Switching points ({len(p['switching_points'])}) ---")
    for s in p["switching_points"][:4]:
        print(f"  [{s['question_id']}] switched at row {s['switched_at_position']}/{s['total_rows']}")
        print(f"       from: {s['switched_from_row']}")
        print(f"       to:   {s['switched_to_row']}")

    print(f"\n--- Verbatim thoughts ({len(p['verbatim_thoughts'])}) ---")
    for t in p["verbatim_thoughts"][:6]:
        print(f"  [{t['question_id']}] {t['label']}: {t['text'][:80]}")

    print(f"\n--- Choices ({len(p['choices'])}) ---")
    for c in p["choices"][:5]:
        print(f"  [{c['question_id']}] {str(c['selected_text'])[:60]}")

    print("=" * 60)


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    people = extract_all(JSON_DIR)

    if people:
        preview_one(people, index=0)
        save_outputs(people, OUTPUT_DIR)
        print("\nDone. Check your output/ folder.")
    else:
        print("\nNo data extracted. Check that JSON_DIR path is correct.")