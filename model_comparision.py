import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Use a complex persona with contradictory traits (e.g., High Openness but Low Income)
persona_id = "00a1r" 

with open(f"output/augmented_blocks/{persona_id}_augmented.txt", "r") as f:
    context = f.read()

# A high-stress financial decision
prompt = f"""{context}
---
SCENARIO: Your car's transmission just blew. It costs $2,500 to fix. 
You currently have $1,200 in savings and your monthly rent is due tomorrow. 
A friend offers to lend you the money, but only if you agree to work for 
their moving company every weekend for the next 6 months for free.

QUESTION: What do you do? Answer in character, reflecting your specific 
financial status and personality traits."""

def test_model(model_name):
    print(f"--- TESTING MODEL: {model_name} ---")
    try:
        completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9, # Increased from 0.7 to force more "personality"
        top_p=0.95       # Allows for more diverse word choices
)
        print(completion.choices[0].message.content)
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 30)

# Run the 8B first (since it's the 'Stress' test)
test_model("llama-3.1-8b-instant")