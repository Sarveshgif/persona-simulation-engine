"""
inference_pipeline.py
─────────────────────
Loads augmented identity blocks and calls Groq LLM to predict survey answers.

Depends on: augment_identity_blocks.py having been run first.
Block files expected at: output/augmented_blocks/{person_id}_augmented.txt
"""

import re
import os
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from groq import Groq

# ── CONFIG ────────────────────────────────────────────────────────────────────
IDENTITY_BLOCKS_DIR = "output/augmented_blocks"   # *_augmented.txt files
OUTPUT_DIR          = "output"

# FIX: 8B → 70B. The 8B model loses early context on 2000-token identity
# blocks and hedges toward neutral answers, killing correlation scores.
MODEL               = "llama-3.3-70b-versatile"
MAX_TOKENS          = 300    # chain-of-thought needs more room than a raw number
RETRY_LIMIT         = 3
SLEEP_BETWEEN_CALLS = 0.3

client = Groq(api_key=os.environ["GROQ_API_KEY"])


# ── QUESTION TYPE DETECTOR ────────────────────────────────────────────────────
SCALE_PATTERNS = [
    (r"\$",                                   "dollar",  None, None),
    (r"how much would you pay",               "dollar",  None, None),
    (r"what.*price|price.*willing",           "dollar",  None, None),
    (r"scale of (\d+)[^\d]+(\d+)",            "likert",  None, None),
    (r"(\d+)[- ]+point scale",                "likert",  1,    None),
    (r"strongly disagree.*strongly agree",    "likert",  1,    7),
    (r"not at all.*extremely",                "likert",  1,    7),
    (r"0.*100",                               "percent", 0,    100),
    (r"how many|how much|how often",          "numeric", None, None),
    (r"yes or no",                            "binary",  0,    1),
    (r"would you|do you|have you",            "binary",  0,    1),
    (r"which of the following",               "mc",      None, None),
    (r"select.*option",                       "mc",      None, None),
]


def detect_question_type(question_text: str, options: list = None) -> dict:
    q = question_text.lower()

    if options and len(options) > 0:
        return {
            "type": "mc",
            "scale_min": 1,
            "scale_max": len(options),
            "format_instruction": (
                f"Think briefly about how THIS person would answer, then write:\n"
                f"ANSWER: [number 1-{len(options)}]"
            )
        }

    for pattern, qtype, smin, smax in SCALE_PATTERNS:
        m = re.search(pattern, q)
        if not m:
            continue

        if qtype == "likert" and smin is None:
            try:
                smin = int(m.group(1))
                smax = int(m.group(2))
            except Exception:
                smin, smax = 1, 7

        instructions = {
            "likert": (
                f"Reason briefly (1-2 sentences) about how THIS specific person would answer "
                f"given their personality scores above, then write:\nANSWER: [integer {smin or 1}-{smax or 7}]"
            ),
            "percent": (
                "Reason briefly about how THIS person would answer, then write:\nANSWER: [number 0-100]"
            ),
            "dollar": (
                "Reason briefly about how THIS person would answer, then write:\nANSWER: [dollar amount as number]"
            ),
            "binary": (
                "Reason briefly about how THIS person would answer, then write:\nANSWER: yes  or  ANSWER: no"
            ),
            "numeric": (
                "Reason briefly about how THIS person would answer, then write:\nANSWER: [number]"
            ),
            "mc": (
                "Reason briefly about how THIS person would answer, then write:\nANSWER: [option number]"
            ),
        }

        return {
            "type": qtype,
            "scale_min": smin,
            "scale_max": smax,
            "format_instruction": instructions.get(qtype, "Write your answer after ANSWER:"),
        }

    return {
        "type": "text",
        "scale_min": None,
        "scale_max": None,
        "format_instruction": (
            "Reason briefly about how THIS person would answer, then write their "
            "response in 1-3 sentences in their own voice after ANSWER:"
        )
    }


# ── ANSWER PARSER ─────────────────────────────────────────────────────────────
# FIX: extract from ANSWER: tag first, then fall back to number scanning.

WORD_TO_NUM = {
    "strongly disagree": 1, "disagree": 2, "somewhat disagree": 2,
    "slightly disagree": 2, "neutral": 4, "neither": 4,
    "somewhat agree": 5, "slightly agree": 5, "agree": 6, "strongly agree": 7,
    "yes": 1, "no": 0, "true": 1, "false": 0,
    "never": 1, "rarely": 2, "sometimes": 3, "often": 4, "always": 5,
    "not at all": 1, "a little": 2, "moderately": 3, "quite a bit": 4, "extremely": 5,
}


def parse_answer(raw: str, question_type: dict):
    raw   = raw.strip()
    qtype = question_type["type"]

    if qtype == "text":
        m = re.search(r"ANSWER:\s*(.+)", raw, re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else raw

    # FIX: try ANSWER: tag first — chain-of-thought puts the clean value here
    answer_match = re.search(r"ANSWER:\s*(-?\d+\.?\d*)", raw, re.IGNORECASE)
    if answer_match:
        val  = float(answer_match.group(1))
        smin = question_type.get("scale_min")
        smax = question_type.get("scale_max")
        if smin is not None and smax is not None:
            val = max(smin, min(smax, val))
        return val

    # ANSWER: tag with yes/no for binary
    if qtype == "binary":
        m = re.search(r"ANSWER:\s*(yes|no)", raw, re.IGNORECASE)
        if m:
            return 1.0 if m.group(1).lower() == "yes" else 0.0

    # Fallback: any number in the response
    numbers = re.findall(r"-?\d+\.?\d*", raw)
    if numbers:
        val  = float(numbers[0])
        smin = question_type.get("scale_min")
        smax = question_type.get("scale_max")
        if smin is not None and smax is not None:
            val = max(smin, min(smax, val))
        return val

    # Fallback: word mapping
    raw_lower = raw.lower()
    for phrase, num in sorted(WORD_TO_NUM.items(), key=lambda x: -len(x[0])):
        if phrase in raw_lower:
            return float(num)

    return None


# ── CALIBRATION SENTENCE BUILDER ──────────────────────────────────────────────
# FIX: reads Big Five percentiles directly from the augmented block text
# (since people_extracted.json has no big_five key — scores live in text files).
# Generates person-specific calibration instructions, not generic rules.

BIG5_PATTERNS = {
    "extraversion":      r"score_extraversion\s*=.*?\((\d+)(?:st|nd|rd|th) percentile\)",
    "agreeableness":     r"score_agreeableness\s*=.*?\((\d+)(?:st|nd|rd|th) percentile\)",
    "conscientiousness": r"wave1_score_conscientiousness\s*=.*?\((\d+)(?:st|nd|rd|th) percentile\)",
    "openness":          r"score_openness\s*=.*?\((\d+)(?:st|nd|rd|th) percentile\)",
    "neuroticism":       r"score_neuroticism\s*=.*?\((\d+)(?:st|nd|rd|th) percentile\)",
}


def build_calibration_sentence(identity_block: str) -> str:
    scores = {}
    for trait, pattern in BIG5_PATTERNS.items():
        m = re.search(pattern, identity_block, re.IGNORECASE)
        if m:
            scores[trait] = int(m.group(1))

    if not scores:
        return ""

    lines = ["RESPONSE CALIBRATION — your answers MUST reflect these extremes:"]
    lines.append("Do NOT default to neutral mid-scale answers unless scores are genuinely mid-range.\n")

    e = scores.get("extraversion")
    if e is not None:
        if e >= 75:
            lines.append(f"  Extraversion={e}th pct → respond as outgoing, assertive, energetic")
        elif e <= 25:
            lines.append(f"  Extraversion={e}th pct → respond as reserved, quiet, low-key")

    a = scores.get("agreeableness")
    if a is not None:
        if a >= 75:
            lines.append(f"  Agreeableness={a}th pct → answer 5-7 on trust/cooperation scales, be generous")
        elif a <= 35:
            lines.append(f"  Agreeableness={a}th pct → answer 1-3 on trust/cooperation scales, be skeptical")

    c = scores.get("conscientiousness")
    if c is not None:
        if c >= 75:
            lines.append(f"  Conscientiousness={c}th pct → respond as organized, rule-following, disciplined")
        elif c <= 25:
            lines.append(f"  Conscientiousness={c}th pct → respond as flexible, spontaneous")

    o = scores.get("openness")
    if o is not None:
        if o >= 75:
            lines.append(f"  Openness={o}th pct → respond as curious, unconventional, experimental")
        elif o <= 35:
            lines.append(f"  Openness={o}th pct → respond as traditional, conventional, practical")

    n = scores.get("neuroticism")
    if n is not None:
        if n >= 70:
            lines.append(f"  Neuroticism={n}th pct → answer toward anxious/negative/cautious end of scales")
        elif n <= 30:
            lines.append(f"  Neuroticism={n}th pct → answer toward calm/stable/positive end of scales")

    return "\n".join(lines) if len(lines) > 2 else ""


# ── CORE PREDICTION FUNCTION ──────────────────────────────────────────────────

def load_identity_block(person_id: str,
                        blocks_dir: str = IDENTITY_BLOCKS_DIR) -> str | None:
    # Looks for *_augmented.txt (output of augment_identity_blocks.py)
    path = Path(blocks_dir) / f"{person_id}_augmented.txt"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def predict_answer(
    identity_block: str,
    question: str,
    options: list = None,
    question_type: dict = None,
) -> dict:
    if question_type is None:
        question_type = detect_question_type(question, options)

    calibration = build_calibration_sentence(identity_block)

    options_str = ""
    if options:
        options_str = "\n\nOPTIONS:\n" + "\n".join(
            f"  {i+1}. {o}" for i, o in enumerate(options)
        )

    system_prompt = f"""You are roleplaying as a specific real person participating in a research survey.
Answer as this exact individual — not as an average person and not neutrally.

{identity_block}

{calibration}

RULES:
- Use the cognitive bias profile to determine HOW this person reasons
- Use the self-concept section to match their voice and emotional register
- Use the personality scores to anchor your position on scales
- Do NOT add disclaimers or break character
- {question_type['format_instruction']}"""

    user_prompt = f"""Survey question:

QUESTION: {question}{options_str}

Respond now:"""

    for attempt in range(RETRY_LIMIT):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ]
            )
            raw    = response.choices[0].message.content.strip()
            parsed = parse_answer(raw, question_type)
            time.sleep(SLEEP_BETWEEN_CALLS)
            return {
                "raw_response":  raw,
                "parsed_value":  parsed,
                "question_type": question_type["type"],
                "scale_min":     question_type.get("scale_min"),
                "scale_max":     question_type.get("scale_max"),
                "parse_success": parsed is not None,
            }
        except Exception as e:
            wait = 2 ** attempt
            print(f"  API error (attempt {attempt+1}): {e} — retrying in {wait}s")
            time.sleep(wait)

    return {"raw_response": None, "parsed_value": None,
            "question_type": question_type["type"], "parse_success": False}


# ── BATCH RUNNER ──────────────────────────────────────────────────────────────

def run_batch(test_cases: list,
              blocks_dir: str = IDENTITY_BLOCKS_DIR,
              output_path: str = f"{OUTPUT_DIR}/predictions.csv") -> pd.DataFrame:
    results = []
    total   = len(test_cases)
    print(f"Running {total} predictions with {MODEL}...")

    for i, case in enumerate(test_cases):
        person_id = str(case["person_id"])
        question  = case["question"]
        options   = case.get("options")

        block = load_identity_block(person_id, blocks_dir)
        if block is None:
            results.append({"person_id": person_id, "question": question[:80],
                             "raw_response": None, "parsed_value": None, "parse_success": False})
            continue

        pred = predict_answer(block, question, options)
        results.append({
            "person_id":     person_id,
            "question":      question[:80],
            "raw_response":  pred["raw_response"],
            "parsed_value":  pred["parsed_value"],
            "question_type": pred["question_type"],
            "parse_success": pred["parse_success"],
        })

        if (i + 1) % 20 == 0:
            success = sum(1 for r in results if r.get("parse_success"))
            print(f"  [{i+1}/{total}] {success} successful so far")

    df = pd.DataFrame(results)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} predictions → {output_path}")
    print(f"Parse success: {df['parse_success'].mean():.1%}")
    return df


# ── EVAL SCORER ───────────────────────────────────────────────────────────────

def score_accuracy(predicted, actual, scale_max=7):
    try:
        return 1.0 - abs(float(predicted) - float(actual)) / scale_max
    except Exception:
        return None


def score_correlation(predictions_df, actuals_df):
    merged  = predictions_df.merge(actuals_df, on=["person_id", "question_id"])
    results = []
    for qid, group in merged.groupby("question_id"):
        preds   = pd.to_numeric(group["predicted_value"], errors="coerce")
        actuals = pd.to_numeric(group["actual_value"],    errors="coerce")
        mask    = preds.notna() & actuals.notna()
        if mask.sum() < 5:
            continue
        try:
            pr, _ = pearsonr(preds[mask],  actuals[mask])
            sr, _ = spearmanr(preds[mask], actuals[mask])
        except Exception:
            pr = sr = None
        results.append({"question_id": qid, "n": mask.sum(),
                         "pearson_r": pr, "spearman_r": sr})

    corr_df = pd.DataFrame(results)
    if len(corr_df):
        print(f"Correlation ({len(corr_df)} questions):")
        print(f"  Mean Pearson r:  {corr_df['pearson_r'].mean():.3f}")
        print(f"  Mean Spearman r: {corr_df['spearman_r'].mean():.3f}")
    return corr_df


def run_eval(people_subset, output_path=f"{OUTPUT_DIR}/eval_results.csv"):
    rows = []
    for person in people_subset:
        for qa in person["holdout_answers"]:
            pred = predict_answer(person["identity_block"], qa["question"])
            acc  = score_accuracy(pred["parsed_value"], qa["actual"], qa.get("scale_max", 7))
            rows.append({"person_id": person["person_id"], "question": qa["question"][:60],
                         "predicted": pred["parsed_value"], "actual": qa["actual"],
                         "accuracy": acc, "parse_success": pred["parse_success"]})
    df    = pd.DataFrame(rows)
    valid = df[df["accuracy"].notna()]
    df.to_csv(output_path, index=False)
    print(f"Eval: {valid['accuracy'].mean():.3f} mean accuracy ({len(valid)}/{len(df)} parsed)")
    return df


# ── SUBMISSION BUILDER ────────────────────────────────────────────────────────

def build_submission(test_questions, person_ids,
                     blocks_dir=IDENTITY_BLOCKS_DIR,
                     output_path=f"{OUTPUT_DIR}/submission.csv"):
    test_cases = [
        {"person_id": pid, "question_id": q["question_id"],
         "question": q["question_text"], "options": q.get("options")}
        for pid in person_ids for q in test_questions
    ]
    print(f"Total calls: {len(test_cases)} ({len(person_ids)} × {len(test_questions)})")

    results = []
    for i, case in enumerate(test_cases):
        block = load_identity_block(case["person_id"], blocks_dir)
        if block is None:
            results.append({**case, "predicted_value": None, "parse_success": False})
            continue
        pred = predict_answer(block, case["question"], case.get("options"))
        results.append({"person_id": case["person_id"], "question_id": case["question_id"],
                         "predicted_value": pred["parsed_value"],
                         "raw_response": pred["raw_response"],
                         "parse_success": pred["parse_success"]})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(test_cases)}")

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Submission → {output_path} | parse: {df['parse_success'].mean():.1%}")
    return df


# ── QUICK TEST ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Calibration test ===")
    sample = """
    score_extraversion = 3.375 (71st percentile)
    score_agreeableness = 4.444 (78th percentile)
    wave1_score_conscientiousness = 4.556 (77th percentile)
    score_openness = 4.6 (92nd percentile)
    score_neuroticism = 2.75 (19th percentile)
    """
    print(build_calibration_sentence(sample))

    print("\n=== Question type detection ===")
    tests = [
        ("On a scale of 1 to 7, how much do you agree?", None),
        ("What percentage of people support this? Enter 0 to 100.", None),
        ("Would you purchase this product?", None),
        ("Which best describes you?", ["A", "B", "C"]),
        ("How much would you pay?", None),
    ]
    for q, opts in tests:
        r = detect_question_type(q, opts)
        print(f"  {r['type']:8s}  {q[:50]}")

    print("\n=== Parser test (ANSWER: tag) ===")
    cases = [
        ("Given high openness, I'd say 6. ANSWER: 6",
         {"type": "likert", "scale_min": 1, "scale_max": 7}),
        ("I'm conservative. ANSWER: no",
         {"type": "binary", "scale_min": 0, "scale_max": 1}),
        ("Considering my income, ANSWER: 45",
         {"type": "percent", "scale_min": 0, "scale_max": 100}),
    ]
    for raw, qt in cases:
        print(f"  '{raw[:55]}' → {parse_answer(raw, qt)}")