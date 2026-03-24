import json
import os
import pandas as pd
from pathlib import Path
from inference_pipeline import predict_answer, load_identity_block

# ── CONFIG ────────────────────────────────────────────────────────────────────
BLOCKS_DIR      = "output/augmented_blocks"
TEST_FILE       = "sample_test_questions.json"   # ← swap to real file when it drops
OUTPUT_PATH     = "output/submission.csv"

# ── LOAD TEST QUESTIONS ───────────────────────────────────────────────────────
with open(TEST_FILE, encoding="utf-8") as f:
    raw_questions = json.load(f)

# Deduplicate — the JSON has one row per person_id × question_id
# We just need unique questions
seen = set()
unique_questions = []
for row in raw_questions:
    qid = row["question_id"]
    if qid not in seen:
        seen.add(qid)

        # Handle options — could be a list or a string like "0 to 100"
        opts = row.get("options")
        if isinstance(opts, str):
            opts = None   # treat "0 to 100" as no options → detector handles it

        # Build question text — prepend context if present
        context = row.get("context")
        question_text = row["question_text"]
        if context:
            question_text = f"[Context: {context}] {question_text}"

        unique_questions.append({
            "question_id":   qid,
            "question_text": question_text,
            "options":       opts,
        })

print(f"Loaded {len(unique_questions)} unique questions")

# ── LOAD ALL PERSON IDS ───────────────────────────────────────────────────────
person_ids = sorted([
    f.stem.replace("_augmented", "")
    for f in Path(BLOCKS_DIR).glob("*_augmented.txt")
])
print(f"Loaded {len(person_ids)} people")
print(f"Total API calls: {len(person_ids)} × {len(unique_questions)} = {len(person_ids) * len(unique_questions)}")

# ── RUN PREDICTIONS ───────────────────────────────────────────────────────────
results = []
total = len(person_ids) * len(unique_questions)
i = 0

for person_id in person_ids:
    block = load_identity_block(person_id, BLOCKS_DIR)
    if block is None:
        print(f"  SKIP {person_id} — no block found")
        continue

    for q in unique_questions:
        i += 1
        pred = predict_answer(
            identity_block=block,
            question=q["question_text"],
            options=q["options"],
        )

        results.append({
            "person_id":       person_id,
            "question_id":     q["question_id"],
            "predicted_value": pred["parsed_value"],
            "raw_response":    pred["raw_response"],
            "question_type":   pred["question_type"],
            "parse_success":   pred["parse_success"],
        })

        if i % 50 == 0:
            success = sum(1 for r in results if r["parse_success"])
            print(f"  [{i}/{total}] done — {success} successful ({success/i:.1%})")

# ── SAVE ──────────────────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)
df = pd.DataFrame(results)
df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✓ Saved {len(df)} predictions → {OUTPUT_PATH}")
print(f"  Parse success rate: {df['parse_success'].mean():.1%}")
print(f"\nSample output:")
print(df[["person_id", "question_id", "predicted_value", "parse_success"]].head(10).to_string(index=False))