import os
import csv
from groq import Groq
from pathlib import Path

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
folder_path = Path("output/augmented_blocks/")
output_csv = "stress_test_results.csv"

# 1. Get all persona files
persona_files = list(folder_path.glob("*.txt"))[:10]  # Start with 10 for a quick test

results = []

print(f"🧪 Starting Batch Stress Test on {len(persona_files)} personas...")

for file_path in persona_files:
    persona_id = file_path.stem.split('_')[0]
    
    with open(file_path, "r") as f:
        context = f.read()

    prompt = f"""{context}
---
SCENARIO: You are at a theme park. You paid $20 for a 'Fast Pass' that hasn't worked all day. 
Now, a staff member says you can 'upgrade' to a Super Pass for another $40 to finally skip the lines.
It's 4:00 PM and the park closes at 6:00 PM.

QUESTION: In 2-3 sentences, do you buy the $40 upgrade? Why or why not?"""

    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5 # Lower temperature for more consistent "personality"
        )
        
        response = completion.choices[0].message.content.strip()
        decision = "YES" if "yes" in response.lower()[:20] or "buy" in response.lower()[:20] else "NO"
        
        results.append({"ID": persona_id, "Decision": decision, "Reasoning": response})
        print(f"✅ Processed {persona_id}: {decision}")

    except Exception as e:
        print(f"❌ Error processing {persona_id}: {e}")

# 2. Save to CSV
with open(output_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["ID", "Decision", "Reasoning"])
    writer.writeheader()
    writer.writerows(results)

print(f"\n📊 BATCH COMPLETE. Results saved to {output_csv}")