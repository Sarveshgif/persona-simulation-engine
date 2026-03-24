import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Pick a persona you know is a 'Conservative Buyer' from your Health Report
persona_id = "00a1r" 

with open(f"output/augmented_blocks/{persona_id}_augmented.txt", "r") as f:
    context = f.read()

test_prompt = f"""{context}

---
SCENARIO: You are at a theme park. You paid $20 for a 'Fast Pass' that hasn't worked all day. 
Now, a staff member says you can 'upgrade' to a Super Pass for another $40 to finally skip the lines.
It's 4:00 PM and the park closes at 6:00 PM.

QUESTION: Do you buy the $40 upgrade? Why or why not?"""

completion = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": test_prompt}]
)

print(f"--- RESPONSE FROM {persona_id} ---")
print(completion.choices[0].message.content)