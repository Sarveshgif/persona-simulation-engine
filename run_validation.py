import json
import os
import time
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# 1. Load the sample test
with open("sample_test_questions.json", "r") as f:
    questions = json.load(f)

# 2. Pick your test personas
test_ids = ["00a1r", "oscdf", "0di48"] 

def get_context(p_id):
    path = f"output/augmented_blocks/{p_id}_augmented.txt"
    with open(path, "r") as f:
        return f.read()

results = []

print(f"🚀 Starting Validation on {len(test_ids)} personas...")

for p_id in test_ids:
    persona_context = get_context(p_id)
    print(f"\n👤 Persona: {p_id}")
    
    for q in questions:
        q_id = q["question_id"]
        q_text = q["question_text"]
        context_str = q.get("context") or "No specific context."
        options = q["options"]
        
        # Build a strict prompt to force an option selection
        prompt = f"""{persona_context}
---
SCENARIO CONTEXT: {context_str}
QUESTION: {q_text}
OPTIONS: {options}

TASK: Based on your personality, financial status, and biases, which option do you choose? 
Provide your answer in this format: 
CHOICE: [Option Text]
REASON: [1 sentence in character]"""

        try:
            completion = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5 # Lower temp for more "stable" choices
            )
            
            response = completion.choices[0].message.content.strip()
            
            # Store structured result
            results.append({
                "persona_id": p_id,
                "question_id": q_id,
                "response": response
            })
            print(f"  ✅ {q_id} Answered")
            time.sleep(0.4) # Respect rate limits

        except Exception as e:
            print(f"  ❌ Error on {q_id}: {e}")

# 3. Save results to a new JSON
with open("final_validation_output.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n📊 BATCH COMPLETE. Check 'final_validation_output.json'")