
---

# 👤 Project Doppelgänger: High-Fidelity Human Behavioral Simulation

## 0. Executive Summary
**Project Doppelgänger** is an end-to-end Machine Learning and LLM-orchestration pipeline designed to solve a core challenge in behavioral science: **Can a digital entity accurately predict the decisions of a specific human being?**

By integrating high-dimensional survey data—including **Big Five Personality Traits**, **Economic Game Theory behaviors** (Ultimatum/Dictator games), and **Cognitive Biases**—into a calibrated LLM framework, this system generates "Digital Twins" capable of responding to novel stimuli with the same biases, contradictions, and quirks as their human counterparts.

---

## 1. System Architecture
The engine follows a multi-stage **Augmentation-to-Inference** pipeline:

### A. Feature Engineering & Persona Augmentation
We process raw demographic and psychometric data (from 233 unique respondents) into **Identity Anchors**. 
* **Psychometric Mapping:** Converting scores for Openness, Conscientiousness, Extraversion, Agreeableness, and Neuroticism into behavioral prompts.
* **Economic Fingerprinting:** Incorporating risk/loss aversion and trust scores to modulate financial decision-making.
* **Cognitive Profiling:** Integrating "Need for Uniqueness" and "Regulatory Focus" to predict social and consumer choices.

### B. The Inference Engine
* **Core Model:** Llama-3.1-8B-Instant (via Groq API).
* **Orchestration:** Python-based batch processing with **Exponential Backoff** to manage high-concurrency API demands.
* **Calibrated Prompting:** A RAG-inspired approach where persona context is dynamically injected as a "System Anchor" to suppress standard AI "Assistant Bias."

---

## 2. The Tech Stack
* **Language:** Python 3.11
* **LLM Provider:** Groq (Llama-3.1-8B)
* **Data Processing:** Pandas, JSON, NumPy
* **Validation:** Custom Behavioral Audit Suite (`eval_logic.py`)
* **Visualization:** Matplotlib, Rich (Terminal UI)

---

## 3. Implementation Workflow

### Step 1: Persona Preparation
The system reads from `output/augmented_blocks/`, where each file contains a "Deep Bio" of the target individual.
```bash
# Example file: 00a1r_augmented.txt
"Subject is a 23-year-old male, MSCS student, High Neuroticism, Low Income (<30k). 
Exhibits Sunk Cost Bias and prefers risk-averse financial decisions..."
```

### Step 2: Validation & Stress Testing
We execute `run_validation.py` to test the digital twin against a set of complex scenarios (Social, Financial, and Ethical).
```python
# To execute the full validation suite
python3 run_validation.py
```

### Step 3: Logic Auditing
To ensure the model is "staying in character," we run `eval_logic.py`. This script performs a **Behavioral Alignment Audit**, checking if the LLM's reasoning matches the subject's known economic and psychological constraints.

---

## 4. Key Findings & Performance
During internal "Stress Tests," the model demonstrated significant **Heterogeneous Decision Making**:

* **Internal Consistency:** High-income personas consistently prioritized "Convenience" and "Time-Saving," while low-income twins (e.g., `00a1r`) cited "Budgetary Constraints" in 100% of applicable responses.
* **Psychological Variance:** Subjects with high "Need for Uniqueness" scores correctly identified non-conformist choices in social scenarios (e.g., Question S3).
* **Confidence Calibration:** On the Zombie Survival Confidence scale (0-100), the "Goal-Oriented" persona (80/100) outperformed the "Anxious" persona (20/100) by **4x**, purely based on identity-driven logic.



---

## 5. Repository Structure
```text
.
├── run_validation.py         # Main inference engine
├── eval_logic.py             # Behavioral alignment auditor
├── complete_test_file.py     # Data formatter for final submission
├── sample_test.json          # Input question set
├── output/
│   └── augmented_blocks/     # Pre-processed persona identities
└── final_validation_output.json # Generated doppelgänger responses
```

---

## 6. Future Roadmap
* **Fine-Tuning:** Moving from prompt-based augmentation to LoRA (Low-Rank Adaptation) fine-tuning on the `personas_json/` granular data.
* **Agentic RAG:** Implementing a recursive search over the person's past survey answers to find similar historical precedents before answering new questions.
* **Quantized Deployment:** Optimizing for 4-bit local deployment to eliminate API latency and costs for large-scale social simulations.

---
**Lead Developer:** Sarvesh Halbe  
**Academic Context:** UC Davis, MSCS | Tech Consulting Background (Deloitte)

**Would you like me to help you export this into a clean Markdown file or help you draft the specific "Methodology" section for your final PDF?**
