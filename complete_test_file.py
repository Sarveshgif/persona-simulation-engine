import json

# Load original and results
with open("sample_test_questions.json", "r") as f:
    original = json.load(f)
with open("final_validation_output.json", "r") as f:
    results = json.load(f)

# Create a mapping for quick lookup
answer_map = {(r['persona_id'], r['question_id']): r['response'] for r in results}

# Fill the nulls
for item in original:
    key = (item['person_id'], item['question_id'])
    if key in answer_map:
        # Just grab the CHOICE part
        full_resp = answer_map[key]
        item['predicted_answer'] = full_resp.split('\n')[0].replace('CHOICE:', '').strip()

# Save the "Hackathon-Ready" file
with open("sample_test_COMPLETED.json", "w") as f:
    json.dump(original, f, indent=2)

print("🔥 DONE. Your completed test file is ready for submission!")