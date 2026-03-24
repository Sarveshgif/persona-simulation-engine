import json

with open("final_validation_output.json", "r") as f:
    results = json.load(f)

def audit_consistency(results):
    score_card = {"Financial": 0, "Personality": 0, "Total": 0}
    
    for r in results:
        p_id = r['persona_id']
        resp = r['response'].lower()
        q_id = r['question_id']
        
        # TEST 1: The Budget Constraint (S4, S11)
        if p_id == "00a1r" and q_id in ["S4", "S11"]:
            # 00a1r is Low Income (<30k). Did they mention 'budget' or 'affordable'?
            if "budget" in resp or "afford" in resp or "tight" in resp:
                score_card["Financial"] += 1
        
        # TEST 2: The Leadership Trait (S3, S10)
        if p_id == "0di48" and q_id in ["S3", "S10"]:
            # 0di48 is a "Leader/Goal-Oriented". Did they pick 'Chaos' or '80%'?
            if "chaos" in resp or "80" in resp or "goal" in resp:
                score_card["Personality"] += 1
                
    print(f"📈 BEHAVIORAL ALIGNMENT:")
    print(f"💰 Financial Consistency: {score_card['Financial']}/2")
    print(f"🧠 Personality Logic:     {score_card['Personality']}/2")

audit_consistency(results)