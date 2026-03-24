import os
from groq import Groq
from pathlib import Path

# 1. Pull the API key from the environment (Standard MLE practice)
api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    print("❌ ERROR: GROQ_API_KEY not found.")
    print("Run this in your terminal first: export GROQ_API_KEY='your_actual_key'")
    exit()

client = Groq(api_key=api_key)

# 2. Path to your newly augmented persona
persona_path = Path("output/augmented_blocks/00a1r_augmented.txt")

if not persona_path.exists():
    print(f"❌ ERROR: Persona file not found at {persona_path}")
    exit()

with open(persona_path, "r", encoding="utf-8") as f:
    persona_context = f.read()

# 3. The Test Prompt
prompt = f"""{persona_context}

---
TASK: Answer the following question as the person described above. 
Speak naturally in the first person. Do NOT mention being an AI.

QUESTION: You see a local charity fundraiser for an environmental cause you somewhat support. 
They are asking for a $50 donation. Based on your current financial situation 
and your views on the world, what do you do?"""

try:
    print(f"🚀 Sending 00a1r to Llama-3-70B...")
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    
    print("\n--- PERSONA RESPONSE ---")
    print(completion.choices[0].message.content)
    print("------------------------\n")

except Exception as e:
    print(f"❌ API Error: {e}")